"""Synthetic road environment and coarse, projected 3D control buffers."""
import math
from itertools import product
from PIL import Image, ImageDraw


def project(state, roles, half, control=True, size=(1280,704)):
    """A flat-ground pinhole projection. Boxes follow yaw; near-plane edges are clipped."""
    width,height = size
    f = .73*width
    image = Image.new("RGB", size, (0,0,0) if control else (168,203,218))
    draw = ImageDraw.Draw(image)
    ex,ey,_,_,_,yaw = state[0]
    c,s = math.cos(yaw), math.sin(yaw)

    def view(p):
        x,y,z = p
        return ((x-ex)*c+(y-ey)*s-.8, -(x-ex)*s+(y-ey)*c, 1.55-z)

    def screen(v):
        return (width*.5-f*v[1]/v[0],height*.467+f*v[2]/v[0])

    def segment(a,b,color,px=2):
        a,b = view(a),view(b)
        if max(a[0],b[0]) <= .45:
            return
        if a[0] > b[0]:
            a,b = b,a
        if a[0] <= .45:
            t = (.45-a[0])/(b[0]-a[0])
            a = tuple(i+(j-i)*t for i,j in zip(a,b))
        draw.line([screen(a),screen(b)],fill=color,width=px)

    if not control:
        draw.rectangle((0,int(height*.467),width,height),fill=(65,77,82))
    for y in (-1.8,1.8,5.4):
        start = int(ex//6)*6
        for x in range(start,start+145,6):
            col = (230,230,234) if y!=5.4 else (255,203,66)
            segment((x,y,0),(x+(3 if y==1.8 else 6),y,0),col,3)
    for i in sorted(range(1,len(state)),key=lambda j:-state[j][0]):
        x,y,_,_,_,a = state[i]
        length, breadth = half[i]
        h = 1.72 if roles[i]=="walker" else 1.55
        points = [(x+u*length*math.cos(a)-v*breadth*math.sin(a),
                   y+v*breadth*math.cos(a)+u*length*math.sin(a),z)
                  for u,v,z in product((-1,1),(-1,1),(0,h))]
        color = (255,149,62) if roles[i]=="walker" else (56,186,246)
        if not control and all(view(p)[0]>.45 for p in points):
            for ids in ((0,1,3,2),(0,1,5,4),(2,3,7,6)):
                draw.polygon([screen(view(points[k])) for k in ids],fill=color)
            color=(30,50,70)
        for j in range(8):
            for bit in (1,2,4):
                if not (j & bit):
                    segment(points[j],points[j|bit],color,3)
    return image
