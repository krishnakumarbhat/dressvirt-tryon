"""Both copies of the web app: sign up on a fresh installation, then put a shirt on a person."""
import io
import pathlib
import re
import shutil
import sys

import cv2 as cv
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2] / "TryYours-Virtual-Try-On"
COPIES = ["webpage-202311001", "webpage-20231110T073429Z-001"]


@pytest.fixture(params=COPIES)
def site(request, tmp_path, monkeypatch):
    """The logged-in client and the views module of a copy without a database."""
    shutil.copytree(ROOT / request.param / "webpage" / "virtualtryon" / "website", tmp_path / "website", ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    for old in [m for m in sys.modules if m == "website" or m.startswith("website.")]:
        monkeypatch.delitem(sys.modules, old)
    from website import create_app

    client = create_app().test_client()
    form = {"email": "a@example.org", "firstName": "Asha", "password1": "secret-12", "password2": "secret-12"}
    assert client.post("/sign-up", data=form).status_code == 302
    return client, sys.modules["website.views"]


def png(image):
    return io.BytesIO(cv.imencode(".png", image)[1].tobytes())


def send(client, person, shirt):
    form = {"person_image": (person, "person.png"), "shirt_image": (shirt, "../../shirt.png")}
    return client.post("/", data=form, content_type="multipart/form-data").get_data(as_text=True)


@pytest.mark.parametrize("channels", [3, 4])
def test_the_page_shows_the_person_with_the_shirt(site, monkeypatch, channels):
    client, views = site
    monkeypatch.setattr(views, "find_shoulders", lambda person: [(40, 30), (80, 30)])
    person, shirt = np.full((120, 120, 3), 200, np.uint8), np.zeros((60, 60, channels), np.uint8)
    shirt[:, :, 1] = 255
    shirt[:, 30:, 3:] = 255
    page = send(client, png(person), png(shirt))
    data = views.base64.b64decode(re.search(r"data:image/png;base64,([^\"]+)", page)[1])
    seen = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
    assert seen.shape == person.shape
    assert seen[50, 85].tolist() == [0, 255, 0]
    assert seen[50, 35].tolist() == ([200, 200, 200] if channels == 4 else [0, 255, 0])
    assert seen[5, 5].tolist() == [200, 200, 200]


def test_a_shirt_may_stand_over_the_edge(site):
    _, views = site
    person, shirt = np.zeros((50, 50, 3), np.uint8), np.full((100, 100, 4), 255, np.uint8)
    assert views.put_on(person, shirt, (2, 2), (48, 2)).all()


def test_the_pose_model_finds_the_shoulders_of_a_real_person(site):
    _, views = site
    person = cv.imread(str(ROOT.parent / "TryYours-Virtual-Try-On-main/HR-VITON-main/test/test/image/00001_00.jpg"))
    (x1, y1), (x2, y2) = views.find_shoulders(person)
    height, width = person.shape[:2]
    assert width * 0.15 < x1 < width * 0.5 < x2 < width * 0.85
    assert abs(y1 - y2) < height * 0.1


def test_no_person_and_no_picture_give_a_message(site):
    client, _ = site
    assert "No shoulders found" in send(client, png(np.zeros((90, 90, 3), np.uint8)), png(np.zeros((9, 9, 4), np.uint8)))
    assert "Please choose two pictures" in send(client, io.BytesIO(b"text"), io.BytesIO(b""))
