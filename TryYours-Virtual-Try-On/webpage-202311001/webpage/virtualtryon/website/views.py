import base64
import pathlib

import cv2 as cv
import numpy as np
from flask import Blueprint, flash, render_template, request
from flask_login import current_user, login_required

views = Blueprint('views', __name__)

POSE_MODEL = pathlib.Path(__file__).with_name('graph_opt.pb')
RIGHT_SHOULDER, LEFT_SHOULDER = 2, 5
SURE = 0.2


def read_image(file, with_alpha=False):
    """Decode an uploaded picture; nothing is written to the disk."""
    data = np.frombuffer(file.read() if file else b'', np.uint8)
    image = cv.imdecode(data, cv.IMREAD_UNCHANGED if with_alpha else cv.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ValueError('Please choose two pictures (png or jpg).')
    if with_alpha:
        if image.dtype != np.uint8:
            image = cv.convertScaleAbs(image, alpha=1 / 256)
        if image.ndim == 2:
            image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
        if image.shape[2] == 3:
            image = cv.cvtColor(image, cv.COLOR_BGR2BGRA)
    return image


def find_shoulders(person):
    """The two shoulder points (x, y), found by the pose model."""
    net = cv.dnn.readNetFromTensorflow(str(POSE_MODEL))
    net.setInput(cv.dnn.blobFromImage(person, 1.0, (368, 368), (127.5, 127.5, 127.5), swapRB=True, crop=False))
    heat = net.forward()[0]
    points = []
    for part in (RIGHT_SHOULDER, LEFT_SHOULDER):
        _, sure, _, (x, y) = cv.minMaxLoc(heat[part])
        if sure <= SURE:
            raise ValueError('No shoulders found. Use a photo of one person from the front.')
        points.append((int(person.shape[1] * x / heat.shape[2]), int(person.shape[0] * y / heat.shape[1])))
    return points


def put_on(person, shirt, right, left):
    """Scale the shirt to the shoulders and blend it over the person; parts outside of the picture are cut off."""
    scale = np.hypot(left[0] - right[0], left[1] - right[1]) * 1.5 / shirt.shape[1]
    width, height = int(scale * shirt.shape[1]), int(scale * shirt.shape[0])
    if min(width, height) < 1:
        raise ValueError('The shoulders are too close together. Use a photo from the front.')
    shirt = cv.resize(shirt, (width, height))
    x, y = right[0] - int(width * 0.15), right[1] - int(height * 0.1)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + width, person.shape[1]), min(y + height, person.shape[0])
    result = person.copy()
    if x0 < x1 and y0 < y1:
        part = shirt[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.float32)
        alpha = part[:, :, 3:] / 255
        result[y0:y1, x0:x1] = np.rint(result[y0:y1, x0:x1] * (1 - alpha) + part[:, :, :3] * alpha)
    return result


@views.route('/', methods=['GET', 'POST'])
@login_required
def home():
    picture = None
    if request.method == 'POST':
        try:
            person = read_image(request.files.get('person_image'))
            shirt = read_image(request.files.get('shirt_image'), with_alpha=True)
            result = put_on(person, shirt, *find_shoulders(person))
            picture = 'data:image/png;base64,' + base64.b64encode(cv.imencode('.png', result)[1]).decode()
        except ValueError as problem:
            flash(str(problem), category='error')
    return render_template('home.html', user=current_user, output_image=picture)
