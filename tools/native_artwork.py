"""Transfer cutout ownership to the supplied PNG without warping its artwork."""
import cv2
import numpy as np

from live2d_ai.build import make_mesh


class NativeArtwork:
    def __init__(self, original, registered, offsets):
        self.original = original
        self.registered = registered
        self.height, self.width = original.shape[:2]
        self.offsets = offsets
        y, x = np.indices(original.shape[:2], dtype=np.float32)
        self.x, self.y = x.copy(), y.copy()
        # Invert the smooth correspondence used to locate masks in the old rig.
        for _ in range(14):
            delta = cv2.remap(offsets, self.x, self.y, cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
            self.x = .5 * (self.x + x - delta[:, :, 0])
            self.y = .5 * (self.y + y - delta[:, :, 1])

    def to_native(self, points):
        xy = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        delta = cv2.remap(self.offsets, xy, None, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        return (xy + delta).reshape(-1, 2).tolist()

    def cutout(self, sprite, x, y, step, use_original, native_silhouette=None, ownership=None):
        h, w = sprite.shape[:2]
        x0, y0 = max(0, x - 36), max(0, y - 36)
        x1, y1 = min(self.width, x + w + 36), min(self.height, y + h + 36)
        bounds = np.s_[y0:y1, x0:x1]
        map_x, map_y = self.x[bounds] - x, self.y[bounds] - y
        premultiplied = sprite.astype(np.float32)
        premultiplied[:, :, :3] *= premultiplied[:, :, 3:4] / 255
        native = cv2.remap(premultiplied, map_x, map_y, cv2.INTER_LINEAR)
        native[:, :, :3] *= 255 / np.maximum(native[:, :, 3:4], 1)
        native = np.clip(np.rint(native), 0, 255).astype(np.uint8)

        if use_original:
            # Exact RGBA for exposed artwork. Only the hidden fills retain
            # the separately supplied backing and locally sampled neck paint.
            registered = self.registered[y:y+h, x:x+w]
            same = np.all(sprite == registered, axis=2)
            owned = same & (sprite[:, :, 3] > 0)
            exact = cv2.remap(owned.astype(np.uint8), map_x, map_y,
                              cv2.INTER_NEAREST).astype(bool)
            native[exact] = self.original[bounds][exact]

        if native_silhouette is not None:
            left, top, right, bottom = native_silhouette
            native[top-y0:bottom-y0, left-x0:right-x0] = self.original[top:bottom, left:right]

        if ownership is not None:
            mask, owns_pixels = ownership
            select = mask[bounds]
            if owns_pixels:
                native[select] = self.original[bounds][select]
            else:
                native[select, 3] = 0

        bx, by, bw, bh = cv2.boundingRect(native[:, :, 3])
        if not bw or not bh:
            raise ValueError(f'Empty native cutout at {(x, y)}')
        native = native[by:by+bh, bx:bx+bw].copy()
        mesh = make_mesh(native[:, :, 3] / 255, x0 + bx, y0 + by, step)
        vertices = np.asarray(mesh['verts'], dtype=np.float32).reshape(-1, 1, 2)
        # Split the sampling to stay below OpenCV's remap dimension limit.
        canonical = []
        for chunk in np.array_split(vertices, 1 + len(vertices) // 16000):
            cx = cv2.remap(self.x, chunk, None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
            cy = cv2.remap(self.y, chunk, None, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
            canonical.extend(np.column_stack((cx, cy)).round(3).ravel().tolist())
        mesh['canonical'] = canonical
        return native, mesh
