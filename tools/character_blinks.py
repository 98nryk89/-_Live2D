"""Build eye-only transitions on the new artwork's native pixel grid."""
import cv2
import numpy as np

BLINK_STEPS = 20
# Native masks follow the eye sockets. The front locks and cheek star remain
# on the base artwork, including where they touch the edges of the eyes.
EYES = {
    'left': ((568, 283, 663, 342), [
        (572,309),(580,302),(592,295),(600,293),(615,291),(640,292),
        (647,298),(651,307),(656,319),(650,329),(635,335),
        (611,335),(595,330),(583,320),
    ]),
    'right': ((697, 282, 801, 342), [
        (705,316),(710,305),(723,295),(739,292),(758,291),(771,294),
        (779,302),(791,304),(796,310),(787,318),(780,327),(768,331),
        (750,334),(724,333),(711,326),
    ]),
}
# Foreground strands traced on the new PNG, inside the socket boundary.
HAIR = {
    'left': [[(595,290),(603,289),(601,295),(598,297),(595,297)]],
    'right': [[(752,286),(759,286),(761,292),(758,293)],
              [(695,285),(705,292),(715,301),(714,305),(704,302)]],
}
# Full extent of the old open lash, including the inner and outer tips.
OPEN_LASH = {
    'left': [(572,309),(582,303),(596,299),(611,296),(634,299),(648,304),(654,314),
             (648,317),(630,311),(607,311),(585,319)],
    'right': [(704,316),(716,307),(730,300),(748,296),(768,299),
              (788,298),(797,306),(800,310),(788,316),(770,311),(738,311),(716,320)],
}
LIDS = {'left': ((36,44),(27,44),(17,43)),
        'right': ((36,45),(27,45),(18,44))}


def native_eye(images, artwork, eye, role):
    box, polygon = EYES[eye]
    x0, y0, x1, y1 = box
    region = np.s_[y0:y1, x0:x1]
    base_paint = artwork.original[region][:,:,:3]
    if role == 'base':
        paint = base_paint.copy()
    else:
        paint = cv2.remap(images[role][:,:,:3], artwork.x[region], artwork.y[region],
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mask = np.zeros(paint.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.asarray(polygon, np.int32)-[x0,y0]], 255)
    for strand in HAIR[eye]:
        cv2.fillPoly(mask, [np.asarray(strand, np.int32)-[x0,y0]], 0)
    mask = np.clip(cv2.distanceTransform(mask, cv2.DIST_L2, 5)/5, 0, 1)
    lash = np.zeros(paint.shape[:2], np.uint8)
    cv2.fillPoly(lash, [np.asarray(OPEN_LASH[eye],np.int32)-[x0,y0]], 255)
    # Cover the original lash at full opacity even where the socket mask feathers.
    # The dark-pixel test leaves light strands and surrounding skin intact.
    ink = (lash>0) & (cv2.cvtColor(base_paint,cv2.COLOR_BGR2GRAY)<130)
    core = cv2.dilate(ink.astype(np.uint8),np.ones((3,3),np.uint8))
    feather = cv2.GaussianBlur(core.astype(np.float32),(5,5),1)
    mask = np.maximum(mask,np.maximum(core,feather))

    if role == 'blink_closed':
        # The supplied closed panel retains a few green iris pixels in the
        # lash line. Keep the stroke and neutralise its green colour only.
        blue, green, red = np.moveaxis(paint.astype(np.int16), 2, 0)
        iris = (green > red+4) & (green > blue+4)
        paint[iris, 1] = np.maximum(red[iris], blue[iris])
        paint[iris, 2] = np.maximum(red[iris], blue[iris])
        # Catchlights from the original iris read as dots in a closed eye.
        # Remove only bright flecks in the middle of the authored lash stroke.
        yy, xx = np.indices(paint.shape[:2])
        centre = 615 if eye=='left' else 751
        band = (np.abs(xx+x0-centre)<18) & (yy+y0>=321) & (yy+y0<=327)
        gray = cv2.cvtColor(paint,cv2.COLOR_BGR2GRAY)
        median = cv2.medianBlur(paint,5)
        dark = cv2.cvtColor(median,cv2.COLOR_BGR2GRAY)
        flecks = band & (dark<72) & (gray.astype(np.int16)>dark.astype(np.int16)+15)
        paint[flecks] = median[flecks]
    return paint, mask, box


def eye_sprite(paint, mask):
    return np.dstack((paint, np.rint(mask*255).astype(np.uint8)))


def warp_lid(paint, source, target):
    height, width = paint.shape[:2]
    yy, xx = np.indices((height,width), dtype=np.float32)
    centre = np.clip(np.minimum(xx[0], width-1-xx[0])/16, 0, 1)
    for x, weight in enumerate(centre):
        upper, lower = np.asarray(source)+(np.asarray(target)-source)*weight
        yy[:,x] = np.interp(yy[:,x], [0,upper,lower,height-1], [0,*source,height-1])
    return cv2.remap(paint, xx, yy, cv2.INTER_LINEAR)


def blink_sprites(images, artwork, eye):
    closed, mask, box = native_eye(images, artwork, eye, 'blink_closed')
    half, _, _ = native_eye(images, artwork, eye, 'blink_half')
    opened, _, _ = native_eye(images, artwork, eye, 'base')
    poses = list(zip((closed,half,opened), LIDS[eye], strict=True))
    frames = []
    steps = BLINK_STEPS//2
    for (start, start_lid), (end, end_lid) in zip(poses, poses[1:]):
        for i in range(steps):
            fraction = i/steps
            lid = np.asarray(start_lid)*(1-fraction)+np.asarray(end_lid)*fraction
            before = warp_lid(start,start_lid,lid)
            after = warp_lid(end,end_lid,lid)
            paint = cv2.addWeighted(before, 1-fraction, after, fraction, 0)
            frames.append(eye_sprite(paint, mask))
    return frames, box
