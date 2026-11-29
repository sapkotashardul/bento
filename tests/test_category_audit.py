import gzip
import json

import pytest

duckdb=pytest.importorskip('duckdb')
from bento.eval import audit_category as audit


def write_rows(path,rows):
    with gzip.open(path,'wt') as f:
        for row in rows:
            f.write(json.dumps(row)+'\n')


def review(user,ts,parent='p',verified=True,rating=5,text='a'*125):
    return dict(user_id=user,timestamp=ts,parent_asin=parent,verified_purchase=verified,
        rating=rating,text=text,title='Review',ignored_field=['x'])


def test_complete_overlap_cutoffs_and_untruncated_dev_history(tmp_path):
    src=tmp_path/'src.gz'; gro=tmp_path/'gro.gz'; meta=tmp_path/'meta.gz'
    source=[review('a',t) for t in [10,10,20,30,35]]
    source += [review('b',10,verified=False),review('source_only',10)]
    source += [review('long',t,parent=f'p{t}') for t in range(1,13)]
    target=[review('a',30,'good'),review('a',40,'missing_metadata'),
        review('b',30,'good',verified=False),review('grocery_only',30,'good'),review('long',30,'good')]
    write_rows(src,source);write_rows(gro,target)
    write_rows(meta,[dict(parent_asin='good',title='Product',features=['Details'],description=[])])
    db=duckdb.connect()
    audit.build_tables(db,src,gro,meta,120)
    report=audit.summarize(db)
    assert report['counts']['overlap_any_review']==3
    assert report['counts']['overlap_verified_in_both']==2
    assert report['counts']['verified_source_duplicates_removed']==1
    assert db.execute("select cutoff,prior_verified,prior_substantive from user_audit where user_id='a'").fetchone()==(30,2,2)
    cases,exclusions=audit.sample_dev(db,'test',32)
    assert len(cases)==1
    assert len(cases[0]['source_observations'])==12
    assert exclusions[0]['user_id']=='long'
    assert all(r['timestamp']<cases[0]['cutoff'] for r in cases[0]['source_observations'])
    assert 'positive_parent' not in cases[0]
    # Restart must reuse complete tables without changing counts or sample membership.
    audit.build_tables(db,src,gro,meta,120)
    assert audit.summarize(db)==report
    assert audit.sample_dev(db,'test',32)==(cases,exclusions)
    db.close()
