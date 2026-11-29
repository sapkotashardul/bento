import hashlib
import math
from types import SimpleNamespace

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
import pytest

from bento.ingress import PacedUploadClient, UploadSession, UploadWorker
from bento.multipart import ChunkedMailbox
from bento.protocol import ProtocolError
from bento.transport import TransportProfile
from bento.storage import CapacityError


def setup_pair(session="test"):
    profile = TransportProfile.load()
    up, down = (AESGCM.generate_key(bit_length=256) for _ in range(2))
    client, server = profile.device_mailboxes(up, down, session)
    return profile, up, down, client, server


def test_large_utf8_message_roundtrips_only_when_all_chunks_arrive():
    _, _, _, client, server = setup_pair()
    body = {"observations": [{"text": "A😀é東京" * 6000}]}
    raw = client.encode_message("large", body)
    count = math.ceil(len(raw) / client.fragment_bytes)
    assert count > 3
    client.enqueue("large", body)
    lengths = []
    for slot in range(count):
        packet = client.send_slot(slot)
        lengths.append(len(packet))
        server.receive_slot(slot, packet)
        if slot < count - 1:
            assert server.take() is None
    assert server.take() == ("large", body)
    assert server.take() is None
    # Idle traffic after completion has exactly the same external body length.
    lengths.append(len(client.send_slot(count)))
    assert set(lengths) == {16384}


def test_missing_fragment_never_delivers_a_partial_message():
    _, _, _, client, server = setup_pair()
    client.enqueue("large", {"text": "x" * 60000})
    server.receive_slot(0, client.send_slot(0))
    client.send_slot(1)  # simulate connection loss
    with pytest.raises(ProtocolError):
        server.receive_slot(2, client.send_slot(2))
    assert server.failed and server.take() is None and server._receiving is None


@pytest.mark.parametrize("attack", ["oversize", "digest", "nonzero_start"])
def test_authenticated_invalid_fragments_fail_closed(attack):
    profile, up, _, _, server = setup_pair()
    raw = b"x"
    total = profile.max_message_bytes + 1 if attack == "oversize" else 1
    offset = 1 if attack == "nonzero_start" else 0
    if offset:
        total = 2
    header = ChunkedMailbox.header.pack(
        2, 1, b"i" * 16, total, offset, 1, hashlib.sha256(b"wrong").digest()
    )
    packet = profile.channel("upload", up, "test").seal(header + raw)
    with pytest.raises(ProtocolError):
        server.receive_slot(0, packet)
    assert server.failed and server._receiving is None and server.take() is None


def test_partial_or_failed_upload_keeps_source_until_commit():
    _, _, _, client, server = setup_pair()
    body = {"text": "preserve every byte 🙂" * 4000}

    class HTTP:
        fail = False

        def post(self, url, *, content, headers):
            if self.fail:
                raise ConnectionError("fixture disconnect")
            slot = int(url.rsplit("/", 1)[1])
            server.receive_slot(slot, content)
            return SimpleNamespace(
                content=server.send_slot(slot), raise_for_status=lambda: None
            )

    http = HTTP()
    uploader = PacedUploadClient("http://testserver", "token", client, client=http)
    uploader.enqueue("source", body)
    uploader.exchange(0)
    assert server.take() is None
    assert uploader.collect_acknowledgements() == []
    assert uploader.pending_uploads()[0]["body"] == body
    http.fail = True
    with pytest.raises(ConnectionError):
        uploader.exchange(1)
    assert uploader.failed and uploader.pending_uploads()[0]["body"] == body

    # Explicit retry in a fresh session, using retained source. No hidden retry.
    _, _, _, retry_client, retry_server = setup_pair("fresh")
    pending = uploader.pending_uploads()[0]
    retry_client.enqueue(pending["id"], pending["body"])
    count = math.ceil(
        len(retry_client.encode_message("source", body)) / retry_client.fragment_bytes
    )
    for slot in range(count):
        retry_server.receive_slot(slot, retry_client.send_slot(slot))
    assert retry_server.take() == ("source", body)


def test_worker_never_sees_incomplete_observation_and_ack_releases_source():
    _, _, _, client, server = setup_pair()
    observation = {
        "id": "o",
        "timestamp": 100,
        "rating": 0,
        "text": "long observation " * 4000,
        "review_title": "",
        "product_title": "",
    }
    body = {"observations": [observation], "as_of": 200}
    calls = []
    builder = SimpleNamespace(
        ingest=lambda user, observations, **kw: calls.append((user, observations))
    )
    session = UploadSession("owner", server)
    worker = UploadWorker(builder, {"owner": session})

    class HTTP:
        def post(self, url, *, content, headers):
            slot = int(url.rsplit("/", 1)[1])
            server.receive_slot(slot, content)
            worker.process_one(session)
            return SimpleNamespace(
                content=server.send_slot(slot), raise_for_status=lambda: None
            )

    uploader = PacedUploadClient("http://testserver", "token", client, client=HTTP())
    uploader.enqueue("large-observation", body)
    count = math.ceil(
        len(client.encode_message("large-observation", body)) / client.fragment_bytes
    )
    for slot in range(count):
        uploader.exchange(slot)
        if slot < count - 1:
            assert calls == []
    assert calls == [("owner", [observation])]
    assert uploader.pending_uploads()  # receipt must actually be consumed
    assert uploader.collect_acknowledgements() == [
        {"id": "large-observation", "status": "committed"}
    ]
    assert uploader.pending_uploads() == []


@pytest.mark.parametrize(
    "error",
    [CapacityError("view_capacity"), ValueError("prompt_exceeds_context_budget")],
)
def test_store_or_model_limit_does_not_discard_retained_source(error):
    _, _, _, client, server = setup_pair()

    def ingest(*args, **kwargs):
        raise error

    session = UploadSession("owner", server)
    worker = UploadWorker(SimpleNamespace(ingest=ingest), {"owner": session})
    body = {"observations": [], "as_of": 200}
    uploader = PacedUploadClient("http://testserver", "token", client, client=object())
    uploader.enqueue("retained", body)
    server.receive_slot(0, client.send_slot(0))
    worker.process_one(session)
    client.receive_slot(0, server.send_slot(0))
    assert uploader.collect_acknowledgements() == [
        {"id": "retained", "status": "rejected"}
    ]
    assert uploader.pending_uploads() == [
        {"id": "retained", "body": body, "status": "rejected"}
    ]
