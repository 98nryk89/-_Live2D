"""Build eye-only transitions on the new artwork's native pixel grid."""
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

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
# These contours follow the strands on the frontal PNG where they cross
# the eyelash. The outer strokes of the eyelash belong to the moving eye.
FOREGROUND_HAIR = {
    'left': [
        [(559,279),(567,279),(569,287),(572,295),(575,301),(574,305),
         (573,309),(579,313),(585,317),(590,324),(594,334),(589,339),
         (557,339),(557,279)],
        [(595,280),(603,280),(603,290),(601,296),(600,298),(598,298),
         (599,293),(598,287)],
    ],
    'right': [
        [(794,279),(819,279),(819,340),(779,340),(781,333),(784,326),
         (789,320),(792,313),(792,309),(792,305),(793,300),(794,292)],
        [(749,280),(758,280),(762,288),(765,295),(766,297),(765,298),
         (763,297),(759,293),(754,287)],
        [(695,280),(703,284),(711,291),(718,297),(716,301),(709,298),
         (701,294),(695,290)],
    ],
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


def curve_near_closed(paint, upper, corners, x0):
    # Shape the nearly closed lash into an arc before the final closed pose.
    # Move the ends only vertically and concentrate the change at the lash.
    y,x = np.indices(paint.shape[:2],dtype=np.float32)
    midpoint = (corners[0]+corners[1])/2-x0
    distance = np.clip(np.abs(x-midpoint)/((corners[1]-corners[0])/2),0,1)
    band = np.clip(1-np.abs(y-upper-3)/8,0,1)
    return cv2.remap(paint,x,y-4*distance**2*band,cv2.INTER_LINEAR)


# Lowest rows of stationary skin shading, traced above the open lid crease.
# Fade out before the crease so the moving lid never leaves a second line.
UPPER_SHADE = {
    'left': [(568,302),(587,299),(610,295),(633,295),(651,300),(662,305)],
    'right': [(697,308),(715,303),(737,296),(758,294),(775,298),(793,302),(808,305)],
}


# Closed crease centres on the clean eye artwork. The frontal closed
# reference has a flatter lid and a softer fold against the hair shadow.
CLOSED_CREASE = {
    'left': [(589,319),(599,314),(612,311),(626,310),(641,313),(653,318)],
    'right': [(712,320),(726,313),(741,310),(755,311),(772,314),(785,319)],
}


def refine_closed_lid(paint, box, eye):
    y,x = np.indices(paint.shape[:2],dtype=np.float32)
    crease_x,crease_y = np.asarray(CLOSED_CREASE[eye]).T
    crease = np.interp(x+box[0],crease_x,crease_y)-box[1]
    horizontal = np.clip(np.minimum(x+box[0]-crease_x[0],crease_x[-1]-x-box[0])/9,0,1)
    # Blend the crease towards the skin just above it. Keep the stroke and
    # lashes separate, and leave the stationary hair and upper shade alone.
    blend = (.28*horizontal*np.clip(1-np.abs(y-crease)/3,0,1))[:,:,None]
    skin = cv2.remap(paint,x,(crease-6).astype(np.float32),cv2.INTER_LINEAR)
    softened = np.rint(paint*(1-blend)+skin*blend).astype(np.uint8)
    centre = (crease_x[0]+crease_x[-1])/2
    radius = (crease_x[-1]-crease_x[0])/2
    middle = np.clip(1-((x+box[0]-centre)/radius)**2,0,1)
    lid_band = np.clip(1-np.abs(y+box[1]-318)/15,0,1)
    return cv2.remap(softened,x,(y-2*middle*lid_band).astype(np.float32),cv2.INTER_LINEAR)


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
        adjusted = warp_lid(paint,source_lid,lid)
        if role=='closed_front':
            adjusted = refine_closed_lid(adjusted,box,eye)
        if role=='half_front_3':
            adjusted = curve_near_closed(adjusted,top,corners[-1],box[0])
        artwork_poses.append((adjusted,lid))
    original = artwork.original[box[1]:box[3],box[0]:box[2],:3]
    x,y = np.meshgrid(np.arange(box[0],box[2]),np.arange(box[1],box[3]))
    shade_x,shade_y = np.asarray(UPPER_SHADE[eye]).T
    shade_weight = np.clip((np.interp(x,shade_x,shade_y)-y)/8,0,1)
    shade_weight = (shade_weight**2*(3-2*shade_weight))[:,:,None]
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
            # Retain the frontal base's shadow where the skin is stationary.
            paint = np.rint(paint*(1-shade_weight)+original*shade_weight).astype(np.uint8)
            frames.append(eye_sprite(paint,mask))
    return frames,box


def register_hair(source, size):
    # Similarity fit to the supplied hair-only PNG using crown landmarks.
    # Work in premultiplied alpha so transparent edges retain their colour.
    affine = np.float32([[.41532646,-.00411737,389.898752],
                        [.00411737,.41532646,-11.186397]])
    paint = source.astype(np.float32)
    paint[:,:,:3] *= paint[:,:,3:4]/255
    return cv2.warpAffine(paint,affine,size,flags=cv2.INTER_LINEAR)


def foreground_hair(artwork, eye, registered_hair, reference_tone):
    # Separate, unwarped foreground. Blinks and expression overlays can
    # repaint the skin underneath while these pixels follow the head.
    polygons = FOREGROUND_HAIR[eye]
    points = np.asarray([point for polygon in polygons for point in polygon],np.int32)
    x,y,w,h = cv2.boundingRect(points)
    matte = np.zeros((h+4,w+4),np.uint8)
    x,y = x-2,y-2
    for polygon in polygons:
        cv2.fillPoly(matte,[np.asarray(polygon,np.int32)-[x,y]],255)
    sprite = artwork.original[y:y+h+4,x:x+w+4].copy()
    if eye=='left':
        # The dark tip at this intersection belongs to the old open lash.
        # Leave it in the eye layer, keeping the pale strand around it.
        yy,xx = np.indices(matte.shape)
        junction = (xx+x>=571)&(xx+x<=578)&(yy+y>=305)&(yy+y<=311)
        ink = cv2.cvtColor(sprite[:,:,:3],cv2.COLOR_BGR2GRAY)<95
        matte[junction&ink] = 0
    sprite[:,:,3] = np.minimum(sprite[:,:,3],cv2.GaussianBlur(matte,(3,3),.55))
    # The side locks in this drawing diverge slightly from the crown fit.
    # Register the left and right boundaries independently at eye height.
    yy,xx = np.indices(sprite.shape[:2],dtype=np.float32)
    xx+=x
    yy+=y
    if eye=='left':
        offset=np.interp(yy,[290,305,320,338],[-1,-5,-8,-10])
        side=np.clip((599-xx)/12,0,1)
    else:
        # The frontal PNG already contains this lock. The old open lash
        # crosses it horizontally, so restore only that thin strip using
        # the same strand immediately above and below the crossing.
        for row in range(309,312):
            fraction = (row-308)/4
            columns = slice(792-x,802-x)
            sprite[row-y,columns,:3] = np.rint(
                (1-fraction)*sprite[308-y,columns,:3] + fraction*sprite[312-y,columns,:3]
            ).astype(np.uint8)
        return translucent_forelock(sprite, eye, xx, yy, reference_tone),x,y
    donor=cv2.remap(registered_hair,(xx-offset).astype(np.float32),yy,cv2.INTER_LINEAR)
    # Reject the red outline fragment attached to the exported hair edge.
    alpha=donor[:,:,3:4]/255
    colors=donor[:,:,:3]/np.maximum(alpha,1e-5)
    blue,green,red=np.moveaxis(colors,2,0)
    residue=(red-green>60)&(red-blue>55)&(green<120)&(yy>299)
    # The supplied transparent edge has dark specks. Derive edge colour
    # from nearby opaque hair and preserve the softer original outline.
    clean_alpha = donor[:,:,3].copy()
    clean_alpha[residue] = 0
    core = cv2.erode((clean_alpha>235).astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    _,nearest = distance_transform_edt(~core,return_indices=True)
    edge = (~core)&(clean_alpha>0)&(colors.mean(axis=2)<205)
    nearby = colors[nearest[0],nearest[1]]
    colors[edge] = .25*colors[edge]+.75*nearby[edge]
    clean_alpha = cv2.GaussianBlur(cv2.medianBlur(clean_alpha,3),(3,3),.5)
    donor[:,:,:3] = colors*clean_alpha[:,:,None]/255
    donor[:,:,3] = clean_alpha
    weight=(side*np.clip((yy-288)/11,0,1)*np.clip((342-yy)/12,0,1))[:,:,None]
    original=sprite.astype(np.float32)
    original[:,:,:3]*=original[:,:,3:4]/255
    composed=original*(1-weight)+donor*weight
    composed[:,:,:3]*=255/np.maximum(composed[:,:,3:4],1)
    return translucent_forelock(composed, eye, xx, yy, reference_tone),x,y


def foreground_reference_tone(reference, eye):
    x,y = (570,310) if eye=='left' else (801,309)
    crop = reference[y-5:y+6,x-7:x+8]
    opaque = (crop[:,:,3]>=245)&(crop[:,:,:3].mean(axis=2)>155)
    return np.median(crop[opaque,:3],axis=0)


def translucent_forelock(sprite, eye, xx, yy, reference_tone):
    sprite = sprite.astype(np.float32,copy=True)
    # A fixed aperture in the foreground lets the far ends of the moving
    # eyelids show through. Only the overlap with each outer corner is tinted.
    overlap = np.clip((593-xx)/8 if eye=='left' else (xx-780)/9,0,1)
    overlap *= np.clip((yy-298)/7,0,1)*np.clip((333-yy)/8,0,1)
    # Keep the original contour, including its antialiasing. Ease into
    # translucency only inside the solid part of the forelock.
    edge_distance = distance_transform_edt(sprite[:,:,3] >= 220)
    interior = np.clip((edge_distance-2)/4,0,1)
    sprite[:,:,3] *= 1-.5*overlap*interior
    # Use only the reference pigment at the lash crossing. Keep the shading
    # (luma), alpha and position of the existing forelock.
    centre_x, centre_y = (575,310) if eye=='left' else (796,310)
    repair = np.clip(1-np.hypot((xx-centre_x)/8,(yy-centre_y)/5),0,1)
    luma = np.array([.114,.587,.299])
    tone = reference_tone + ((sprite[:,:,:3]-reference_tone)@luma)[:,:,None]
    sprite[:,:,:3] += .6*repair[:,:,None]*(tone-sprite[:,:,:3])
    return np.clip(np.rint(sprite),0,255).astype(np.uint8)
