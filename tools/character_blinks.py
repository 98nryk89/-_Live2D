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
# Measured upper and lower lid rows in the two native eye crops.
LIDS = {
    # Authored closed stroke, closed stroke placed at the lower lid, open aperture.
    'left': ((31,37),(37,43),(17,43)),
    'right': ((30,37),(37,44),(18,44)),
}


def align_closed(original, closed):
    """Align the supplied closed face using features above the eyes."""
    if closed is None or closed.shape != original.shape:
        raise ValueError('Expected a closed-eye PNG matching the frontal canvas')
    mask = np.zeros(original.shape[:2],np.uint8)
    mask[45:283,460:875] = 255
    sift = cv2.SIFT_create(5000)
    target, descriptors = sift.detectAndCompute(cv2.cvtColor(original,cv2.COLOR_BGRA2GRAY),mask)
    source, closed_descriptors = sift.detectAndCompute(cv2.cvtColor(closed,cv2.COLOR_BGRA2GRAY),None)
    matches = cv2.BFMatcher().knnMatch(descriptors,closed_descriptors,k=2)
    good = [a for a,b in matches if a.distance < .72*b.distance]
    if len(good) < 15:
        raise ValueError('Too few shared hair landmarks in the closed-eye PNG')
    points = np.float32([source[m.trainIdx].pt for m in good])
    goals = np.float32([target[m.queryIdx].pt for m in good])
    affine, inliers = cv2.estimateAffinePartial2D(points,goals,method=cv2.RANSAC,
                                                  ransacReprojThreshold=2.5)
    if affine is None or inliers.sum()<15:
        raise ValueError('Could not align the closed-eye PNG to the frontal artwork')
    return cv2.warpAffine(closed,affine,original.shape[1::-1],flags=cv2.INTER_LINEAR)


def native_eye(images, artwork, eye, role):
    box, polygon = EYES[eye]
    x0, y0, x1, y1 = box
    region = np.s_[y0:y1, x0:x1]
    base_paint = artwork.original[region][:,:,:3]
    if role == 'base':
        paint = base_paint.copy()
    elif role == 'closed_front':
        paint = images[role][region][:,:,:3].copy()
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
    closed, mask, box = native_eye(images, artwork, eye, 'closed_front')
    opened, _, _ = native_eye(images, artwork, eye, 'base')
    source_lid, closed_lid, open_lid = LIDS[eye]
    # Both endpoints share a lower edge. Move the supplied closed stroke down
    # once, keeping the hair and the edges of the eye patch in place.
    closed = warp_lid(closed,source_lid,closed_lid)
    rows = np.arange(mask.shape[0])[:,None,None]
    columns = np.arange(mask.shape[1])
    centre = np.clip(np.minimum(columns,mask.shape[1]-1-columns)/16,0,1)[None,:,None]
    frames = []
    for i in range(BLINK_STEPS):
        openness = i/BLINK_STEPS
        top = closed_lid[0]+(open_lid[0]-closed_lid[0])*openness
        lid = (top,open_lid[1])
        before = warp_lid(closed,closed_lid,lid)
        after = warp_lid(opened,open_lid,lid)
        real_top = open_lid[0]+(top-open_lid[0])*centre
        # Preserve the pupil and lower lid beneath the descending upper lid.
        # A narrow transition at the lash avoids a visible hard mask edge.
        aperture = np.clip((rows-real_top-5)/4,0,1)
        aperture *= min(1,openness*5)
        near_open = np.clip((openness-.78)/.22,0,1)
        blend = max(openness,near_open)
        ink = before*(1-blend)+after*blend
        paint = np.rint(ink*(1-aperture)+opened*aperture).astype(np.uint8)
        frames.append(eye_sprite(paint,mask))
    return frames, box
