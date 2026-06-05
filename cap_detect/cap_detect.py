"""
摄像头实时 YOLOv8 目标检测（预览模式）。
打开 /dev/video11 摄像头，逐帧进行 NPU 推理，通过 cv.imshow 实时显示检测画面。
按 'q' 键退出，不保存视频文件。支持摄像头断连自动重连。
"""
import cv2 as cv
import numpy as np
import subprocess
from rknnlite.api import RKNNLite

# 此处理适用于yolov8导出适用于rk平台的npu推理以及后处理
# .rknn需要有九个输出头(小中大,位置，类别，置信度)

# PATH
MODEL_PATH = './yolov8_fp.rknn'
# varible
NEW_SHAPE = (640,640)
OBJ_THRESH = 0.45
NMS_THRESH = 0.45

'''**********************预处理**********************'''

# imread的图像(h,w,c) 期望的形状(元组) 填充颜色(默认黑色) 是否返回额外信息
def letter_box(img,new_shape,pad_color=(0,0,0),info_need=False):
    if isinstance(new_shape,int):
        new_shape = (new_shape,new_shape)

    # HWC
    shape = img.shape[:2]

    # 缩放比例
    r = min(new_shape[0] / shape[0],new_shape[1] / shape[1])

    # 计算缩放后实际宽高和new_shape(期望)之间的像素长度
    real_shape = int(round(shape[0] * r)), int(round(shape[1] * r))
    dh,dw = new_shape[0] - real_shape[0], new_shape[1] - real_shape[1]

    # 各取一半
    dh /= 2
    dw /= 2

    # +-0.1是尽量使平均
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    # 如果图像完全符合new_shape
    if real_shape == shape:
        pass
    else:
        # resize需要(w,h) 和前面imread返回的是相反的(h,w,c)
        img = cv.resize(img,(real_shape[1],real_shape[0]),interpolation=cv.INTER_LINEAR)

    # 最好都执行一次填充
    img = cv.copyMakeBorder(img,top,bottom,left,right,cv.BORDER_CONSTANT,value=pad_color)
    
    if info_need:
        return img, r, (dh,dw)
    else:
        return img
'''**********************后处理**********************'''

# 数学处理函数

# 映射
def sigmoid(x):
    x = 1 / (1 + np.exp(-x))

    return x

# 转概率
# eg:沿着axis=2分布可能是1,5,10,151,6126,...之类的
# 对他们求和再除得到0.1,0.2,0.5之类的概率
def softmax(x):
    # 去掉最大值，否则如果有1000,则e^1000会越界
    # 将所有的值都减去最大值不仅保证数字安全，也不影响后续结果
    x = x - np.max(x,axis=2,keepdims=True)

    x = np.exp(x)

    # 求和再除得到概率
    x = x / np.sum(x,axis=2,keepdims=True)

    return x

# 分支处理

# 回归分支处理
# (1,64,h,w)
def box_process(position,stride):
    # 转为4 * 16，表示四个方向
    x = position.reshape(1,4,16,position.shape[2],position.shape[3])

    # 将刻度bin转概率
    x = softmax(x)

    # 权重计算距离
    # 用sigma 从0开始索引依次乘概率再求和
    # 先取一个只有索引的五维数组，和x对齐
    weight = np.arange(16,dtype=np.float32).reshape(1,1,16,1,1)
    # 沿着axis=2计算加权和
    # distance.shape (1,4,80,80)求和后消掉了bin维度
    distance = (x * weight).sum(axis=2)

    # 取一个网格图计算x1y1x2y2
    h,w = position.shape[2],position.shape[3]
    # 使用矩阵坐标系而不是xy的笛卡尔坐标系
    grid_y,grid_x = np.meshgrid(np.arange(h),np.arange(w),indexing='ij')
    grid_y = grid_y.astype(np.float32)
    grid_x = grid_x.astype(np.float32)

    # grid_y,grid_x都是格子左上角，而计算的加权和是格子中心到四个边的距离
    # 取出cxcy
    center_x = grid_x + 0.5
    center_y = grid_y + 0.5

    # 计算x1y1x2y2
    x1 = center_x - distance[0,0,:,:]
    y1 = center_y - distance[0,1,:,:]
    x2 = center_x + distance[0,2,:,:]
    y2 = center_y + distance[0,3,:,:]

    # 按照比例放大到原图
    x1 = x1 * stride
    y1 = y1 * stride
    x2 = x2 * stride
    y2 = y2 * stride

    # 将x1等形状为(h.w)重排为一维h*w
    x1 = x1.reshape(-1)
    y1 = y1.reshape(-1)
    x2 = x2.reshape(-1)
    y2 = y2.reshape(-1)

    # 将四个一维数组堆叠为N行4列的数组方便后续nms等处理
    # 因为需要N行4列所以axis=1，具体问ai(解释麻烦我自己也半懂)
    boxes = np.stack([x1,y1,x2,y2],axis=1)

    return boxes

# 类别分支处理
def cls_process(cls_branch):
    cls_branch = cls_branch.reshape(cls_branch.shape[1],cls_branch.shape[2],cls_branch.shape[3])

    # 取出类别最大值和对应的索引
    cls_grid_max = np.max(cls_branch,axis=0)
    labels_name = np.argmax(cls_branch,axis=0)

    # 展平一维
    scores = cls_grid_max.reshape(-1)
    labels = labels_name.reshape(-1)

    return scores,labels

# 置信度分支处理
# 此处仅为示例，rk平台推理后的类别分支已经融合了置信度
def conf_process(conf_branch):
    conf = conf_branch.reshape(conf_branch.shape[2],conf_branch.shape[3])

    # sigmoid将logits映射到[0,1]
    conf = sigmoid(conf)

    # 展平处理
    conf = conf.reshape(-1)

    return conf

# 融合
def filter_boxes(boxes,cls_scores,labels,confs):
    # 计算最终分数
    final_scores = confs * cls_scores

    # 取出高分索引 (返回满足条件的索引)
    keep = np.where(final_scores > OBJ_THRESH)

    return boxes[keep],labels[keep],final_scores[keep]

# NMS处理 按照IOU取出IOU最大的框
def nms_boxes(boxes,scores):
    # 按列排布取出
    x1 = boxes[:,0]
    y1 = boxes[:,1]
    w = boxes[:,2] - boxes[:,0]
    h = boxes[:,3] - boxes[:,1]

    # 面积
    areas = w * h

    # 排序 (返回索引)
    order = scores.argsort()[::-1] # 从小到大排序，加-1从大到小

    keep = []
    while order.size > 0:
        # 取当前最高分框
        i = order[0]
        keep.append(i)

        # 比较左上角
        xx1 = np.maximum(x1[i],x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x1[i] + w[i], x1[order[1:]] + w[order[1:]])
        yy2 = np.minimum(y1[i] + h[i], y1[order[1:]] + h[order[1:]])

        # 比较右下角
        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        # 计算IOU
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]

    return np.array(keep)
    
# 后处理
def post_process(outputs):
    # 准备储存结果
    all_box = []
    all_cls = []
    all_label = []
    all_conf = []
    stride = (8,16,32)
    for i in range(3):
        box = box_process(outputs[i * 3],stride[i])
        cls_score,label = cls_process(outputs[i * 3 + 1])
        conf = conf_process(outputs[i * 3 + 2])

        all_box.append(box)
        all_cls.append(cls_score)
        all_label.append(label)
        all_conf.append(conf)
    
    # 拼接
    boxes = np.concatenate(all_box)
    cls_scores = np.concatenate(all_cls)
    labels = np.concatenate(all_label)
    confs = np.concatenate(all_conf)

    # 融合
    final_boxes,final_labels,final_confs = filter_boxes(boxes,cls_scores,labels,confs)

    # NMS极大值处理(防止框重叠)
    # 前提是同类
    nms_boxes_list = []
    nms_labels_list = []
    nms_scores_list = []
    for c in set(final_labels):
        inds = np.where(final_labels == c)
        keep = nms_boxes(final_boxes[inds],final_confs[inds])
        if len(keep) != 0:
            nms_boxes_list.append(final_boxes[inds][keep])
            nms_labels_list.append(final_labels[inds][keep])
            nms_scores_list.append(final_confs[inds][keep])
    if not nms_boxes_list:
        return None,None,None
    
    boxes = np.concatenate(nms_boxes_list)
    labels = np.concatenate(nms_labels_list)
    scores = np.concatenate(nms_scores_list)

    return boxes,labels,scores

# 处理视频流
def rknn_detect_video():
    rknn = RKNNLite()
    rknn.load_rknn(MODEL_PATH)
    ret = rknn.init_runtime()

    if ret != 0:
        print("fail")
        return

    import time as _time

    def open_camera():
        # 先重置摄像头设备
        subprocess.run(["v4l2-ctl", "-d", "/dev/video11", "--set-ctrl=exposure=500"], stderr=subprocess.DEVNULL)
        subprocess.run(["v4l2-ctl", "-d", "/dev/video11", "--set-ctrl=analogue_gain=100"], stderr=subprocess.DEVNULL)
        _time.sleep(0.3)

        cap = cv.VideoCapture(11)
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)  # 减小缓冲区，避免堆积旧帧
        if not cap.isOpened():
            print("无法打开摄像头")
            return None
        # 设置参数 (通过子设备)
        subprocess.run(["v4l2-ctl", "-d", "/dev/v4l-subdev2", "--set-ctrl=exposure=500"])
        subprocess.run(["v4l2-ctl", "-d", "/dev/v4l-subdev2", "--set-ctrl=analogue_gain=100"])
        _time.sleep(0.5)

        # 丢弃前几帧（通常是黑帧或过期帧）
        for _ in range(5):
            cap.grab()
        return cap

    cap = open_camera()
    if cap is None:
        return

    frame_count = 0

    while True:
        # 使用 grab() + retrieve() 并丢弃超时帧
        ret = cap.grab()
        if not ret:
            print("\n摄像头超时，尝试重连...")
            cap.release()
            _time.sleep(1)
            cap = open_camera()
            if cap is None:
                break
            # 重连后再 grab 一次，确保稳定
            cap.grab()
            continue

        ret, frame = cap.retrieve()
        if not ret:
            continue

        img, r, (dh, dw) = letter_box(frame,NEW_SHAPE,info_need=True)
        img = np.expand_dims(img,axis=0)
        
        # 推理
        outputs = rknn.inference(inputs=[img])

        boxes,classes,scores = post_process(outputs)

        if boxes is not None:
            for box, cls_id, score in zip(boxes, classes,scores):
                x1 = (box[0] - dw) / r
                y1 = (box[1] - dh) / r
                x2 = (box[2] - dw) / r
                y2 = (box[3] - dh) / r
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                cv.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"class{int(cls_id)} {score:.2f}"
                cv.putText(frame, label, (x1, y1 - 5),
                            cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv.imshow('RKNN YOLOv8 Detection', frame)
        if cv.waitKey(1) & 0xFF == ord('q'):
            break

        frame_count += 1       
        print(f"\r已处理 {frame_count}帧", end='')

    cv.destroyAllWindows()
    cap.release()
    rknn.release()
        
# 主函数

if __name__ == '__main__':
    rknn_detect_video()
