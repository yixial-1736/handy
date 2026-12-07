import http.client, json, time
from urllib.parse import quote

import pytest

import hk_server
from conftest import outline


@pytest.fixture(scope="module")
def api(recon):
    srv, port = hk_server.start(0)

    def call(method, path, body=None, host=None, origin=None, raw=False):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
        h = {"Host": host or f"127.0.0.1:{port}", **({"Origin": origin.format(port=port)} if origin else {})}
        c.request(method, path, None if body is None else json.dumps(body), h)
        r = c.getresponse(); b = r.read(); c.close()
        return r.status, b if raw or r.status in (403, 405) else json.loads(b)
    yield call
    srv.shutdown()


@pytest.fixture(scope="module")
def name(api, recon):
    code, j = api("POST", "/api/open", {"path": str(recon.parent)})
    assert code == 200 and j["added"] == [recon.name]
    return recon.name


def wait(get):
    for _ in range(240):
        j = get()
        if j["state"] != "running":
            return j
        time.sleep(0.5)
    raise TimeoutError


def test_page(api):
    code, b = api("GET", "/", raw=True)
    assert code == 200 and b"<title>Handy</title>" in b


@pytest.mark.parametrize("kw", [dict(host="evil.example"), dict(origin="https://evil.example"), dict(origin="null")])
def test_other_sites_are_refused(api, kw, tmp_path):
    assert api("GET", "/api/subjects", **kw)[0] == 403
    assert api("POST", "/api/open", {"path": str(tmp_path)}, **kw)[0] == 403


def test_own_page_is_allowed(api):
    assert api("GET", "/api/subjects", origin="http://127.0.0.1:{port}")[0] == 200


def test_no_files_outside_the_subject(api, name):
    for p in ("/hk_core.py", f"/slices/{quote(name)}/..%2F..%2Fannotations.json", f"/slices/{quote(name)}/meta.json"):
        assert api("GET", p, raw=True)[0] in (403, 404)


def test_annotate_then_band(api, name, recon):
    code, meta = api("GET", "/api/meta/" + quote(name))
    assert code == 200 and meta["z"] == [48, 49, 50, 51, 52] and len(meta["gyri"]) == 5
    code, b = api("GET", f"/slices/{quote(name)}/z50.png", raw=True)
    assert code == 200 and b[:4] == b"\x89PNG"

    a = dict(done=True, note="", slices={"50": [outline(meta, 50, (-40.0, 7.0, 40.0), half=4)]})
    code, j = api("POST", "/api/annotations", {"subjects": {name: a}})
    assert code == 200 and j["changed"] == [name]
    assert json.load(open(recon / "hand_knob/annotations.json"))["subjects"][name] == a

    code, meta = api("POST", "/api/zlevels", {"name": name, "z": [54, 56]})
    assert meta["z"] == [50, 54, 56]                                   # the marked slice is kept

    code, j = api("POST", "/api/band", {"name": name})
    j = wait(lambda: api("GET", "/api/job/" + j["job"])[1])
    assert j["state"] == "done", j
    assert j["result"]["rows"][0]["band_mm2"] > 50
    assert api("GET", "/band/" + quote(name), raw=True)[1][:4] == b"\x89PNG"

    assert wait(lambda: api("GET", "/api/lateral/" + quote(name))[1])["state"] == "done"
    for f in ("L.png", "R_knob.png"):
        assert api("GET", f"/lateral/{quote(name)}/{f}", raw=True)[1][:4] == b"\x89PNG"


def test_inspect_and_export(api, name, tmp_path):
    code, j = api("GET", "/api/inspect/" + quote(name))
    assert code == 200 and all(f["state"] == "ok" for f in j["files"])
    assert api("POST", "/api/export", {"names": ["nobody"], "dest": str(tmp_path)})[0] == 400
    code, j = api("POST", "/api/export", {"names": [name], "dest": str(tmp_path)})
    j = wait(lambda: api("GET", "/api/job/" + j["job"])[1])
    assert j["state"] == "done" and j["result"]["subjects"][0]["status"] == "ok", j
    assert (tmp_path / j["result"]["folder"].split("/")[-1] / "masks" / f"{name}_knob_band.nii.gz").exists()


def test_damaged_annotations_do_not_stop_the_app(api, name, recon):
    f = recon / "hand_knob/annotations.json"; keep = f.read_text()
    try:
        f.write_text("{broken")
        assert hk_server.State().subjects == {}                        # starts, skips the subject
        assert f.read_text() == "{broken"                              # and leaves the file for repair
    finally:
        f.write_text(keep)
    assert list(hk_server.State().subjects) == [name]
