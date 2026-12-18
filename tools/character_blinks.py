"""Build eye-only transitions on the new artwork's native pixel grid."""
import cv2
import numpy as np

BLINK_STEPS = 24
POSES = ('closed_front', 'half_front_3', 'half_front_2', 'half_front_1', 'base')
# Native masks follow the eye sockets. The front locks and cheek star remain
# on the base artwork, including where they touch the edges of the eyes.
EYES = {
    'left': ((568, 283, 663, 342), [
        (569,306),(580,302),(592,295),(600,293),(615,291),(640,292),
        (647,298),(654,306),(660,319),(655,329),(635,335),
        (611,335),(589,332),(572,328),(569,319),
    ]),
    'right': ((697, 282, 808, 342), [
        (701,319),(704,309),(710,305),(723,295),(739,292),(758,291),(771,294),
        (779,302),(791,302),(803,305),(804,321),(789,329),(768,331),
        (750,334),(724,333),(702,329),
    ]),
}
# Foreground strands traced on the new PNG, inside the socket boundary.
HAIR = {
    'left': [[(595,290),(603,289),(601,295),(598,297),(595,297)]],
    'right': [[(752,286),(759,286),(761,292),(758,293)],
              [(695,285),(705,292),(715,301),(714,305),(704,302)]],
}
# Visible locks traced from base_front. The lower points stop at the lash;
# the mask never cuts a gap through the long front and outer locks.
FIXED_HAIR = {
    'left': [[(567,282),(588,282),(588,292),(583,299),(579,300),
              (573,305),(568,307),(565,308)],
             [(595,282),(603,283),(602,291),(599,295),(596,295),(595,293)]],
    'right': [[(694,281),(700,285),(707,292),(716,298),(715,302),(709,304),
               (701,300),(696,295)],
              [(750,282),(755,283),(761,291),(764,295),(762,296),(758,293)],
              [(793,282),(810,282),(810,312),(802,309),(798,305),
               (799,301),(798,297)]],
}
# Full extent of the old open lash, including the inner and outer tips.
OPEN_LASH = {
    'left': [(572,309),(582,303),(596,299),(611,296),(634,299),(648,304),(654,314),
             (648,317),(630,311),(607,311),(585,319)],
    'right': [(704,316),(716,307),(730,300),(748,296),(768,299),
              (788,298),(797,306),(800,310),(788,316),(770,311),(738,311),(716,320)],
}
# Measured lash tips in the aligned PNGs, from closed to open.
CORNERS = {
    'left': ((574,648),(585,655),(579,652),(575,652),(574,653)),
    'right': ((709,781),(719,789),(718,792),(718,795),(716,796)),
}
# Source lid rows within the crop, and the normalized upper-lid path.
LIDS = {
    'left': (((34,43),(32,43),(33,43),(24,43),(16,43)), (34,32,29,24,16), 43),
    'right': (((35,44),(33,44),(34,44),(27,44),(18,44)), (35,33,31,25,18), 44),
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
        paint = images['open_front'][region][:,:,:3].copy()
    elif role == 'closed_front' or role.startswith('half_front_'):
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
    distance = cv2.distanceTransform(1-core,cv2.DIST_L2,5)
    feather = np.clip(1-distance/5,0,1)
    feather = feather*feather*(3-2*feather)
    mask = np.maximum(mask,feather)

    return paint, mask, box


def eye_sprite(paint, mask):
    return np.dstack((paint, np.rint(mask*255).astype(np.uint8)))


def warp_lid(paint, source, target):
    height, width = paint.shape[:2]
    yy, xx = np.indices((height,width), dtype=np.float32)
    centre = np.clip(np.minimum(xx[0], width-1-xx[0])/5, 0, 1)
    for x, weight in enumerate(centre):
        upper, lower = np.asarray(source)+(np.asarray(target)-source)*weight
        yy[:,x] = np.interp(yy[:,x], [0,8,upper,lower,height-1], [0,8,*source,height-1])
    return cv2.remap(paint, xx, yy, cv2.INTER_LINEAR)


def register_corners(paint, x0, source, target, upper_lid):
    # Match each authored pose to the open eye's two lash tips. The mapping
    # is fixed per pose, and interpolation never changes those x coordinates.
    y, x = np.indices(paint.shape[:2],dtype=np.float32)
    width = paint.shape[1]
    anchors = [0,target[0]-x0,target[1]-x0,width-1]
    samples = [0,source[0]-x0,source[1]-x0,width-1]
    dx = np.interp(x,anchors,samples)-x
    # Keep the forehead and the strands above the eyelash in their original
    # positions. Width correction only applies around the moving eye.
    mix = np.clip((y-(upper_lid-10))/6,0,1)
    mix *= np.clip((upper_lid+26-y)/7,0,1)
    return cv2.remap(paint,(x+dx*mix).astype(np.float32),y,cv2.INTER_LINEAR)


def blink_sprites(images, artwork, eye):
    sources, upper_path, lower = LIDS[eye]
    corners = CORNERS[eye]
    artwork_poses = []
    for role, source_lid, top, source_corners in zip(POSES,sources,upper_path,corners,strict=True):
        paint, mask, box = native_eye(images,artwork,eye,role)
        paint = register_corners(paint,box[0],source_corners,corners[-1],source_lid[0])
        lid = (top,lower)
        if role=='closed_front':
            # Hairless art supplies the lid; keep residual side contours
            # out of the skin above the lash at either outside corner.
            y,x = np.indices(mask.shape)
            side = (x+box[0]<589) if eye=='left' else (x+box[0]>780)
            shadow = (side & (y+box[1]<316)
                      & (cv2.cvtColor(paint,cv2.COLOR_BGR2GRAY)<165))
            erase = cv2.dilate(shadow.astype(np.uint8),np.ones((3,3),np.uint8))
            paint = cv2.inpaint(paint,erase,3,cv2.INPAINT_TELEA)
        artwork_poses.append((warp_lid(paint,source_lid,lid),lid))
    protected = np.zeros(mask.shape,np.uint8)
    x0,y0 = box[:2]
    for strand in FIXED_HAIR[eye]:
        cv2.fillPoly(protected,[np.asarray(strand,np.int32)-[x0,y0]],255)
    # This foreground coverage is applied after all other eye mask changes.
    hair = cv2.GaussianBlur(protected,(5,5),.8)/255
    mask *= 1-hair
    original = artwork.original[box[1]:box[3],box[0]:box[2],:3]
    # Align lid strokes before blending each pair; all three supplied
    # intermediate drawings are complete keyframes in the resulting strip.
    frames = []
    steps = BLINK_STEPS//(len(POSES)-1)
    for (start,start_lid),(end,end_lid) in zip(artwork_poses,artwork_poses[1:]):
        for i in range(steps):
            amount = i/steps
            lid = (start_lid[0]+(end_lid[0]-start_lid[0])*amount,lower)
            before = warp_lid(start,start_lid,lid)
            after = warp_lid(end,end_lid,lid)
            paint = cv2.addWeighted(before,1-amount,after,amount,0)
            if end_lid == artwork_poses[-1][1]:
                # Reach the exact original open colours before disabling
                # the overlay, keeping the opening transition continuous.
                paint = cv2.addWeighted(paint,1-amount**3,original,amount**3,0)
            frames.append(eye_sprite(paint,mask))
    return frames,box
