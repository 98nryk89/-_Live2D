"""Register the revised original to the approved rig and adapt aligned references."""
from pathlib import Path
import hashlib
import json

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / 'character_materials/mukachi_kachi'
PROJECT = ROOT / 'projects/mukachi_kachi'
ALIGNED = PROJECT / 'aligned'
REVISED = PROJECT / 'aligned_revised'
EXPRESSIONS = ('mouth_a', 'mouth_i', 'mouth_e', 'smile', 'surprise',
               'blink_open', 'blink_half', 'blink_closed')


def load(path):
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise ValueError(f'Expected RGBA PNG: {path}')
    return image


def register(old, revised):
    """Sample new paint onto the 0.12.2 rig grid using structural correspondence."""
    if old.shape != revised.shape:
        raise ValueError('Revised original dimensions differ from the rig canvas')
    yy, xx = np.indices(old.shape[:2], dtype=np.float32)
    clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(12, 10))

    def guide(image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        alpha = image[:, :, 3].astype(np.float32) / 255
        composite = np.rint(alpha * gray + (1 - alpha) * 185).astype(np.uint8)
        return clahe.apply(composite)

    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(0)
    initial = np.dstack((np.full_like(xx, 4), np.full_like(yy, 9)))
    offsets = flow.calc(guide(old), guide(revised), initial)
    offsets = cv2.GaussianBlur(np.clip(offsets, -35, 35), (0, 0), 6)
    # Keep the bottom crop continuous and retain the full original canvas.
    fade = np.clip((old.shape[0] - 1 - yy) / 30, 0, 1)
    offsets[:, :, 1] *= fade
    rgba = revised.astype(np.float32)
    rgba[:, :, :3] *= rgba[:, :, 3:4] / 255
    aligned = cv2.remap(rgba, xx + offsets[:, :, 0], yy + offsets[:, :, 1],
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    aligned[:, :, :3] *= 255 / np.maximum(aligned[:, :, 3:4], 1)
    return np.clip(np.rint(aligned), 0, 255).astype(np.uint8), offsets


def weighted_blur(values, weights, sigma):
    weight = cv2.GaussianBlur(weights, (0, 0), sigma)
    numer = cv2.GaussianBlur(values * weights[:, :, None], (0, 0), sigma)
    return numer / np.maximum(weight[:, :, None], 1e-5), weight


def adapt_paint(source, old, revised, backing=False):
    """Transfer the revised local palette while retaining authored feature ink."""
    reference = old[:, :, :3].astype(np.float32)
    target = revised[:, :, :3].astype(np.float32)
    paint = source[:, :, :3].astype(np.float32)
    visible = (old[:, :, 3] > 180) & (revised[:, :, 3] > 180)
    delta = target - reference
    result = np.zeros_like(paint)
    total = np.zeros(old.shape[:2], np.float32)
    # Match comparable colour locally so gold, fabric, skin and dark lines
    # do not inherit the corrections of adjacent painted materials.
    lab = [cv2.cvtColor(rgb / 255, cv2.COLOR_BGR2LAB) for rgb in (reference, paint)]
    palette = ((23, 0, 0), (40, 20, 12), (53, 27, 38), (73, 34, 57),
               (77, 20, 22), (92, 7, 9), (52, -30, 6), (72, -24, -19),
               (43, 20, -39), (87, 2, 45))
    for centre in palette:
        similarity = []
        for colours in lab:
            d = (colours - centre) / (20, 22, 24)
            similarity.append(np.exp(-np.sum(d*d, axis=2) / 2).astype(np.float32))
        correction, confidence = weighted_blur(delta, similarity[0] * visible, 19)
        weight = similarity[1] * np.minimum(confidence / .10, 1)
        result += correction * weight[:, :, None]
        total += weight
    correction = result / np.maximum(total[:, :, None], .001)
    updated = paint + correction
    if backing:
        # Wherever the supplied backing agrees with the old visible painting,
        # use the new painting itself. Hidden regions still use the supplied art.
        similarity = np.max(np.abs(paint - reference), axis=2)
        reuse = np.clip((22 - similarity) / 16, 0, 1) * visible
        updated = updated * (1 - reuse[:, :, None]) + target * reuse[:, :, None]
    adapted = source.copy()
    adapted[:, :, :3] = np.clip(np.rint(updated), 0, 255).astype(np.uint8)
    return adapted


def main():
    original = MATERIALS / 'base_revised.png'
    old = load(MATERIALS / 'base.png')
    revised, offsets = register(old, load(original))
    REVISED.mkdir(parents=True, exist_ok=True)
    np.save(REVISED / 'offsets.npy', offsets)
    cv2.imwrite(str(REVISED / 'base.png'), revised)
    for role in (*EXPRESSIONS, 'clean_backing'):
        path = ALIGNED / f'{role}.png'
        cv2.imwrite(str(REVISED / path.name), adapt_paint(load(path), old, revised, role == 'clean_backing'))
    manifest = {
        'source': str(original.relative_to(ROOT)),
        'sha256': hashlib.sha256(original.read_bytes()).hexdigest(),
        'coordinate_reference': '0.12.2 base.png',
        'size': list(revised.shape[1::-1]),
        'registration': 'DIS structural registration, premultiplied-alpha sampling',
        'median_offset_xy': np.median(offsets[old[:, :, 3] > 220], axis=0).tolist(),
        'expressions': 'local material-conditioned palette transfer; authored shapes retained',
    }
    (PROJECT / 'revised_base_materials.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + '\n'
    )


if __name__ == '__main__':
    main()
