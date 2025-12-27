import cv2
import numpy as np
import os
import sys

# -------------------- 1. 灰度 + 高斯 -------------------- #
def rgb2gray(img):
    return 0.299*img[:,:,2] + 0.587*img[:,:,1] + 0.114*img[:,:,0]

def gaussian_kernel(k=5, s=1.0):
    x,y = np.mgrid[-(k//2):k//2+1, -(k//2):k//2+1]
    g = np.exp(-(x**2+y**2)/(2*s**2))
    return g/g.sum()

def conv2d(img, k):
    p = k.shape[0]//2
    pad = np.pad(img, p, mode='constant')
    out = np.zeros_like(img, dtype=np.float32)
    for i in range(p, pad.shape[0]-p):
        for j in range(p, pad.shape[1]-p):
            out[i-p,j-p] = (pad[i-p:i+p+1, j-p:j+p+1] * k).sum()
    return out

# -------------------- 2. 手写 Sobel + Canny -------------------- #
def sobel(img):
    kx = np.array([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=np.float32)
    ky = np.array([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=np.float32)
    gx = conv2d(img, kx)
    gy = conv2d(img, ky)
    g  = np.sqrt(gx**2 + gy**2)
    theta = np.arctan2(gy, gx)
    return g, theta

def nms(g, theta):
    h,w = g.shape
    out = np.zeros_like(g)
    theta = (theta*180/np.pi) % 180
    for i in range(1,h-1):
        for j in range(1,w-1):
            t = theta[i,j]
            if (0<=t<22.5) or (157.5<=t<=180):
                q,r = g[i,j+1], g[i,j-1]
            elif 22.5<=t<67.5:
                q,r = g[i+1,j-1], g[i-1,j+1]
            elif 67.5<=t<112.5:
                q,r = g[i+1,j], g[i-1,j]
            else:
                q,r = g[i-1,j-1], g[i+1,j+1]
            if g[i,j]>=q and g[i,j]>=r:
                out[i,j] = g[i,j]
    return out

def double_threshold(nms, low=50, high=150):
    strong = 255
    weak   = 50
    out = np.zeros_like(nms, dtype=np.uint8)
    strong_i, strong_j = np.where(nms >= high)
    weak_i,   weak_j   = np.where((nms >= low) & (nms < high))
    out[strong_i, strong_j] = strong
    out[weak_i,   weak_j]   = weak
    # 8-连接
    for i in range(1, out.shape[0]-1):
        for j in range(1, out.shape[1]-1):
            if out[i,j]==weak and np.any(out[i-1:i+2, j-1:j+2]==strong):
                out[i,j] = strong
            elif out[i,j]==weak:
                out[i,j] = 0
    return out

def canny(img):
    blur = conv2d(img, gaussian_kernel())
    g, theta = sobel(blur)
    nms_img  = nms(g, theta)
    return double_threshold(nms_img)

# -------------------- 3. 手写霍夫 -------------------- #
def hough_lines(edge, rho_step=1, theta_step=np.pi/180, thresh=90):
    h,w = edge.shape
    max_rho = int(np.sqrt(h**2 + w**2))
    rhos  = np.arange(-max_rho, max_rho+1, rho_step)
    thetas = np.arange(0, np.pi, theta_step)
    acc = np.zeros((len(rhos), len(thetas)), dtype=np.int32)
    yx = np.where(edge>0)
    for y,x in zip(yx[0], yx[1]):
        for t_idx, t in enumerate(thetas):
            rho = int(x*np.cos(t) + y*np.sin(t))
            r_idx = np.argmin(np.abs(rhos - rho))
            acc[r_idx, t_idx] += 1
    # 取峰值
    lines = []
    flat = acc.flatten()
    idx  = np.argsort(flat)[-80:]   # 前 80 峰值
    for i in idx:
        if flat[i] < thresh: continue
        r_idx, t_idx = np.unravel_index(i, acc.shape)
        lines.append((rhos[r_idx], thetas[t_idx]))
    return lines

# -------------------- 4. 分左右 + 画荧光绿 -------------------- #
def split_lr(lines, shape):
    h,w = shape[:2]
    left, right = [], []
    for rho, theta in lines:
        if abs(theta) < np.pi/180*15:   # 忽略水平
            continue
        m = -np.cos(theta)/(np.sin(theta)+1e-9)
        b = rho/(np.sin(theta)+1e-9)
        if m < -0.3:
            left.append((m,b))
        elif m > 0.3:
            right.append((m,b))
    def avg(lines):
        if not lines: return None
        return np.mean([l[0] for l in lines]), np.mean([l[1] for l in lines])
    return avg(left), avg(right)

def draw_fluo(img, lr_info):
    """荧光绿 #00FF00 描线"""
    left, right = lr_info
    h,w = img.shape[:2]
    overlay = img.copy()
    # 荧光绿 BGR
    fluo = (0, 255, 0)
    thickness = 12
    def line_pts(m_b):
        if m_b is None: return None
        m,b = m_b
        y1, y2 = h, int(h*0.6)
        x1 = int((y1 - b)/m)
        x2 = int((y2 - b)/m)
        return (x1,y1), (x2,y2)
    lp = line_pts(left)
    rp = line_pts(right)
    if lp:
        cv2.line(overlay, lp[0], lp[1], fluo, thickness)
    if rp:
        cv2.line(overlay, rp[0], rp[1], fluo, thickness)
    return overlay

# -------------------- 5. 主流程 -------------------- #
def main():
    img_path = sys.argv[1] if len(sys.argv)>1 else 'show.png'
    if not os.path.isfile(img_path):
        print('[-] 未找到图像:', img_path); sys.exit(1)

    bgr = cv2.imread(img_path)
    gray = rgb2gray(bgr).astype(np.uint8)
    edge = canny(gray)
    lines = hough_lines(edge, thresh=100)
    print('[+] 霍夫线数量:', len(lines))
    left, right = split_lr(lines, bgr.shape)
    print('左车道 (m,b):', left)
    print('右车道 (m,b):', right)
    fluo = draw_fluo(bgr, (left, right))
    cv2.imwrite('result.jpg', fluo)
    print('[+] 荧光绿车道线已保存为 result.jpg')

    # 可选预览
    cv2.imshow('fluo green lanes', fluo)
    cv2.waitKey(0); cv2.destroyAllWindows()

if __name__ == '__main__':
    main()