"""Complete category-overlap/history audit. No models and no benchmark mutation.

Optional dependency: duckdb==1.4.3. All output contains private joining data and
must stay in an ignored local results/data directory. Review samples are DEV only.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as f:
        os.chmod(tmp, 0o600)
        json.dump(value, f, indent=2)
        f.write('\n')
    tmp.replace(path)


def emit(stage, **fields):
    print(json.dumps({'stage': stage, **fields}), flush=True)


def build_tables(db, source, grocery, metadata, min_chars):
    def create(name, query):
        if db.execute('select count(*) from information_schema.tables where table_name=?', [name]).fetchone()[0]:
            emit('reuse_table', name=name)
            return
        start = time.monotonic()
        emit('start_table', name=name)
        db.execute(f'CREATE TABLE {name} AS {query}')
        emit('table_complete', name=name, rows=db.execute(f'select count(*) from {name}').fetchone()[0], seconds=round(time.monotonic()-start, 1))

    create('grocery_raw', f'''SELECT user_id, parent_asin AS parent, timestamp AS ts,
        rating, coalesce(verified_purchase, false) AS verified
        FROM read_json({literal(grocery)}, format='newline_delimited', columns={{
        user_id:'VARCHAR', parent_asin:'VARCHAR', timestamp:'BIGINT',
        rating:'DOUBLE', verified_purchase:'BOOLEAN'}})''')
    create('grocery', 'SELECT DISTINCT * FROM grocery_raw')
    create('usable_metadata', f'''SELECT DISTINCT parent_asin AS parent
        FROM read_json({literal(metadata)}, format='newline_delimited', columns={{
        parent_asin:'VARCHAR', title:'VARCHAR', description:'JSON', features:'JSON'}})
        WHERE length(trim(coalesce(title,'')))>0 AND
        (coalesce(json_array_length(description),0)>0 OR coalesce(json_array_length(features),0)>0)''')
    create('grocery_users', '''SELECT g.user_id, bool_or(g.verified) AS any_verified,
        max(struct_pack(ts := g.ts, parent := g.parent)) FILTER
          (WHERE g.verified AND g.rating=5 AND m.parent IS NOT NULL) AS positive,
        bool_or(g.verified AND g.rating=5) AS has_verified_5star
        FROM grocery g LEFT JOIN usable_metadata m USING(parent) GROUP BY g.user_id''')
    create('source_raw', f'''SELECT user_id, parent_asin AS parent, timestamp AS ts,
        rating, coalesce(verified_purchase,false) AS verified,
        coalesce(title,'') AS review_title, coalesce(text,'') AS text
        FROM read_json({literal(source)}, format='newline_delimited', columns={{
        user_id:'VARCHAR', parent_asin:'VARCHAR', timestamp:'BIGINT', rating:'DOUBLE',
        verified_purchase:'BOOLEAN', title:'VARCHAR', text:'VARCHAR'}})''')
    create('source_users', '''SELECT user_id, bool_or(verified) AS any_verified
        FROM source_raw GROUP BY user_id''')
    # Deduplication key matches the existing audit: (user, parent, timestamp, text).
    # Deterministic minimum chooses metadata if duplicate copies disagree.
    create('source', f'''SELECT user_id,parent,ts,text,min(rating) AS rating,
        min(review_title) AS review_title,
        length(trim(text, chr(9)||chr(10)||chr(11)||chr(12)||chr(13)||' '))>={int(min_chars)} AS substantive
        FROM source_raw WHERE verified GROUP BY user_id,parent,ts,text''')
    create('cutoffs', '''SELECT s.user_id, g.positive.ts AS cutoff,
        g.positive.parent AS positive_parent FROM source_users s JOIN grocery_users g USING(user_id)
        WHERE g.positive IS NOT NULL''')
    create('history', '''SELECT c.user_id,c.cutoff,c.positive_parent,
        count(s.user_id) AS prior_verified,
        count(s.user_id) FILTER (WHERE s.substantive) AS prior_substantive,
        coalesce(sum(length(s.text)) FILTER (WHERE s.substantive),0) AS substantive_chars,
        min(s.ts) FILTER (WHERE s.substantive) AS oldest_substantive,
        max(s.ts) FILTER (WHERE s.substantive) AS newest_substantive,
        count(s.user_id) FILTER (WHERE s.substantive AND c.cutoff-s.ts<=365.25*86400000) AS substantive_past_year
        FROM cutoffs c LEFT JOIN source s ON s.user_id=c.user_id AND s.ts<c.cutoff
        GROUP BY c.user_id,c.cutoff,c.positive_parent''')
    create('grocery_prior', '''SELECT c.user_id,
        count(g.user_id) FILTER (WHERE g.verified) AS prior_grocery_verified,
        count(g.user_id) FILTER (WHERE g.parent=c.positive_parent) AS earlier_positive_reviews
        FROM cutoffs c LEFT JOIN grocery g ON g.user_id=c.user_id AND g.ts<c.cutoff
        GROUP BY c.user_id''')
    create('user_audit', 'SELECT * FROM history JOIN grocery_prior USING(user_id)')


def summarize(db):
    def scalar(q):
        return db.execute(q).fetchone()[0]
    counts = {
        'source_raw_reviews': scalar('select count(*) from source_raw'),
        'source_raw_users': scalar('select count(*) from source_users'),
        'grocery_raw_reviews': scalar('select count(*) from grocery_raw'),
        'grocery_raw_users': scalar('select count(*) from grocery_users'),
        'overlap_any_review': scalar('select count(*) from source_users join grocery_users using(user_id)'),
        'overlap_verified_in_both': scalar('select count(*) from source_users s join grocery_users g using(user_id) where s.any_verified and g.any_verified'),
        'overlap_with_verified_5star_grocery': scalar('select count(*) from source_users join grocery_users using(user_id) where has_verified_5star'),
        'overlap_with_usable_positive_metadata': scalar('select count(*) from cutoffs'),
        'verified_source_duplicates_removed': scalar('select count(*) from source_raw where verified')-scalar('select count(*) from source'),
    }
    subsets = {
        'all_usable_cutoffs': 'true',
        'at_least_one_prior_substantive': 'prior_substantive>=1',
        'at_least_three_prior_substantive': 'prior_substantive>=3',
        'legacy_history_limits': 'prior_substantive>=3 and prior_verified<=40 and prior_grocery_verified<=60',
        'legacy_history_limits_and_novel_positive': 'prior_substantive>=3 and prior_verified<=40 and prior_grocery_verified<=60 and earlier_positive_reviews=0',
        'no_upper_history_limits_and_novel_positive': 'prior_substantive>=3 and earlier_positive_reviews=0',
    }
    distributions = {}
    for name, where in subsets.items():
        rows = db.execute(f'''SELECT count(*), min(prior_substantive),
            quantile_disc(prior_substantive,[0.25,0.5,0.75,0.9,0.95,0.99]),max(prior_substantive),
            quantile_disc(prior_verified,[0.25,0.5,0.75,0.9,0.95,0.99]),max(prior_verified),
            quantile_disc(substantive_chars,[0.5,0.9,0.95,0.99]),
            median((cutoff-oldest_substantive)/86400000.0),
            median((cutoff-newest_substantive)/86400000.0),
            count(*) FILTER(WHERE substantive_past_year>=1)
            FROM user_audit WHERE {where}''').fetchone()
        distributions[name] = dict(zip([
            'users','min_substantive','substantive_p25_p50_p75_p90_p95_p99','max_substantive',
            'verified_p25_p50_p75_p90_p95_p99','max_verified','chars_p50_p90_p95_p99',
            'median_oldest_substantive_age_days','median_newest_substantive_age_days',
            'users_with_substantive_review_in_past_year'], rows))
    thresholds = {str(n):scalar(f'select count(*) from user_audit where prior_substantive>={n}') for n in [1,3,5,9,10,20,40]}
    return {'counts': counts, 'history_distributions': distributions,
            'users_by_minimum_prior_substantive_reviews': thresholds}


def sample_dev(db, seed, count):
    # No knowledge of target title, candidate set or model performance affects sampling.
    # Novel-item/target-history rules match the intended benchmark, but source counts
    # have no upper limit. This sample remains development-only regardless of findings.
    db.execute('''CREATE OR REPLACE TEMP TABLE dev_selection AS SELECT user_id,cutoff,prior_verified,prior_substantive,
        sha256(?||':'||user_id) AS selection_hash FROM user_audit
        WHERE prior_substantive>=3 AND earlier_positive_reviews=0
        ORDER BY selection_hash LIMIT ?''', [seed,count])
    rows=db.execute('SELECT * FROM dev_selection ORDER BY selection_hash').fetchall()
    by_user={r[0]:[] for r in rows}
    observations=db.execute('''SELECT s.user_id,s.parent,s.ts,s.rating,s.review_title,s.text,s.substantive
        FROM source s JOIN dev_selection d ON s.user_id=d.user_id AND s.ts<d.cutoff
        ORDER BY d.selection_hash,s.ts,s.parent,s.text''').fetchall()
    for user,*row in observations:
        by_user[user].append(row)
    cases, exclusions = [], []
    for user, cutoff, verified, substantive, digest in rows:
        case_id = 'hhdev_'+digest[:16]
        cases.append({'case_id':case_id,'cutoff':cutoff,'prior_verified':verified,
            'prior_substantive':substantive,'source_observations':[
                dict(zip(['parent_asin','timestamp','rating','review_title','text','substantive'],r))
                for r in by_user[user]]})
        exclusions.append({'case_id':case_id,'user_id':user})
    return cases, exclusions


def add_source_titles(cases, metadata_path):
    wanted = {r['parent_asin'] for c in cases for r in c['source_observations']}
    titles = {}
    with gzip.open(metadata_path,'rt') as f:
        for line in f:
            row=json.loads(line)
            if row.get('parent_asin') in wanted:
                titles[row['parent_asin']]=row.get('title','')
    for c in cases:
        for r in c['source_observations']:
            r['product_title']=titles.get(r['parent_asin'],'')
    return sum(not r['product_title'] for c in cases for r in c['source_observations'])


def main():
    import duckdb
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--source',default='Health_and_Household')
    p.add_argument('--target',default='Grocery_and_Gourmet_Food')
    p.add_argument('--min-chars',type=int,default=120)
    p.add_argument('--seed',default='bento-hh-feasibility-v1')
    p.add_argument('--dev-users',type=int,default=32)
    args=p.parse_args()
    os.umask(0o077)
    args.out.mkdir(parents=True,exist_ok=True)
    source=args.cache/f'{args.source}.jsonl.gz'
    grocery=args.cache/f'{args.target}.jsonl.gz'
    metadata=args.cache/f'meta_{args.target}.jsonl.gz'
    inputs=[source,grocery,metadata]
    config={'version':'category-audit-v1','source':args.source,'target':args.target,
        'min_chars':args.min_chars,'seed':args.seed,'dev_users':args.dev_users,
        'files':[{'path':str(f.resolve()),'bytes':f.stat().st_size,'mtime_ns':f.stat().st_mtime_ns} for f in inputs]}
    config_path=args.out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('Audit inputs/settings changed: choose a new --out directory')
    save(config_path,config)
    db=duckdb.connect(str(args.out/'audit.duckdb'))
    db.execute("SET memory_limit='4GB'")
    db.execute('SET threads=4')
    db.execute('SET preserve_insertion_order=false')
    db.execute(f'SET temp_directory={literal(args.out/"spill")}')
    build_tables(db,source,grocery,metadata,args.min_chars)
    report=summarize(db)
    report.update({'protocol':config,'models_run':0,'candidate_sampling_complete':False,
        'limitations':['A review timestamp is not a purchase timestamp.',
          'Metadata is a later catalog snapshot, not an as-of catalog.',
          'Verified flags and review length do not certify truthful or useful evidence.',
          'Review dates do not establish when a preference began or expired.',
          'No recommendation-quality measurements or candidate feasibility check yet.']})
    report['input_manifests']={}
    for path in inputs:
        manifest=path.with_suffix(path.suffix+'.manifest.json')
        if manifest.exists():
            report['input_manifests'][path.name]=json.loads(manifest.read_text())
    report['validation']={
        'null_source_user_or_timestamp':db.execute('select count(*) from source_raw where user_id is null or ts is null').fetchone()[0],
        'null_grocery_user_or_timestamp':db.execute('select count(*) from grocery_raw where user_id is null or ts is null').fetchone()[0],
        'substantive_exceeds_verified':db.execute('select count(*) from user_audit where prior_substantive>prior_verified').fetchone()[0],
        'future_or_tied_history_endpoints':db.execute('select count(*) from user_audit where oldest_substantive>=cutoff or newest_substantive>=cutoff').fetchone()[0],
    }
    if any(report['validation'].values()):
        raise ValueError(f"Audit validation failed: {report['validation']}")
    save(args.out/'report.json',report)
    emit('summary',**report['counts'],thresholds=report['users_by_minimum_prior_substantive_reviews'])
    cases,exclusions=sample_dev(db,args.seed,args.dev_users)
    source_metadata=args.cache/f'meta_{args.source}.jsonl.gz'
    missing=add_source_titles(cases,source_metadata) if source_metadata.exists() else None
    save(args.out/'development_review.json',{'seed':args.seed,'development_only':True,
        'target_outcomes_hidden':True,'missing_product_titles':missing,'cases':cases})
    save(args.out/'development_exclusions.json',exclusions)
    db.close()
    emit('audit_complete',out=str(args.out),development_users=len(cases),missing_product_titles=missing)


if __name__=='__main__':
    main()
