import math
from pathlib import Path
import pytest
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from bento.protocol import FrameCodec,GrantAuthority,ProtocolError
from bento.schema import FeatureSchema
from bento.eval.metrics import ranking_metrics,paired_bootstrap
from bento.eval.audit_amazon import positive_before_source_cutoff


def test_frames_hide_payload_length_and_reject_replay():
    key=AESGCM.generate_key(bit_length=256)
    sender=FrameCodec(key,b"ingest")
    receiver=FrameCodec(key,b"ingest")
    a=sender.seal(b"health observation")
    b=sender.seal(dummy=True)
    c=sender.seal(b"x"*sender.max_payload)
    assert len(a)==len(b)==len(c)==4096
    assert receiver.open(a)==b"health observation"
    with pytest.raises(ProtocolError): receiver.open(a)
    assert receiver.open(b) is None
    assert receiver.open(c)==b"x"*sender.max_payload
    with pytest.raises(ProtocolError): sender.seal(b"x"*(sender.max_payload+1))
    wrong=FrameCodec(key,b"fetch")
    with pytest.raises(ProtocolError): wrong.open(a)


def test_grant_binds_user_app_view_expiry_and_revocation():
    now=[100]
    authority=GrantAuthority(clock=lambda:now[0])
    token=authority.issue("u1","food-app","Food",ttl=10)
    claim=authority.verify(token,app="food-app",user="u1",view="Food")
    for kwargs in [{"app":"evil"},{"app":"food-app","view":"Health"},{"app":"food-app","user":"u2"}]:
        with pytest.raises(ProtocolError): authority.verify(token,**kwargs)
    authority.revoked.add(claim["grant_id"])
    with pytest.raises(ProtocolError): authority.verify(token,app="food-app")
    authority.revoked.clear()
    now[0]=110
    with pytest.raises(ProtocolError): authority.verify(token,app="food-app")


def test_enum_rejects_extra_text_and_unknown_features():
    schema=FeatureSchema(Path(__file__).resolve().parents[1]/"schema.dev.json")
    entry={"feature":"texture.soft","action":"PREFER"}
    assert schema.validate("Food",[entry])==[entry]
    for bad in [{**entry,"because":"medical condition"},{"feature":"diagnosis.diabetes","action":"PREFER"},
                {"feature":"texture.soft","action":"MUST_AVOID"},
                {"feature":"texture.soft","action":["PREFER"]}]:
        with pytest.raises(ValueError): schema.validate("Food",[bad])
    with pytest.raises(ValueError): schema.validate("Food",[entry,entry])


def test_metrics_and_user_pairing():
    rel={"a":1,"b":0,"c":0,"d":0,"e":0,"f":0}
    assert ranking_metrics(list(rel),rel)["ndcg_at_5"]==1
    assert ranking_metrics(["b","a","c","d","e","f"],rel)["ndcg_at_5"]==pytest.approx(1/math.log2(3))
    assert ranking_metrics(["b","c","d","e","f","a"],rel)["ndcg_at_5"]==0
    assert paired_bootstrap({"u":1},{"u":0},draws=100)["ci95"]==[1,1]
    with pytest.raises(ValueError): paired_bootstrap({"u":1},{"v":0})


def test_cutoff_excludes_ties_and_future_observations():
    rows=[{"timestamp":t,"text":"x"*130} for t in (1,2,3,4,5)]
    prior,substantive=positive_before_source_cutoff(rows,{"timestamp":3})
    assert [r["timestamp"] for r in prior]==[1,2]
    assert len(substantive)==2
