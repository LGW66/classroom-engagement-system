#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
课堂专注度分析系统 - 主应用程序

该应用程序使用YOLOv8姿态估计模型进行学生行为识别和专注度分析，
支持图片、短视频和长视频分析，并集成AI功能生成智能分析报告。

主要功能：
1. 实时视频流处理和分析
2. 学生行为识别（玩手机、睡觉、书写、交谈等）
3. 专注度评分计算
4. AI智能分析报告生成
5. CSV报告导出

技术栈：
- Flask: Web框架
- OpenCV: 图像处理
- YOLOv8: 姿态估计
- AI Provider: 多AI服务支持（Ollama/OpenAI/通义千问）
"""

import os
import cv2
import numpy as np
import time
from flask import Flask, render_template, request, Response, jsonify, send_from_directory
from ultralytics import YOLO
import json

# 尝试导入AI服务模块
try:
    from ai_provider import ai_provider, init_default_services
    AI_AVAILABLE = True
    init_default_services()  # 初始化默认AI服务
except ImportError:
    AI_AVAILABLE = False
    print("Warning: AI provider not available")

# 初始化Flask应用
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'  # 上传文件存储目录
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)  # 确保目录存在

# ==================== 全局状态变量 ====================
current_engagement_scores = []    # 当前专注度分数列表（用于绘图）
current_behavior_labels = []      # 当前行为标签列表
video_paused = False              # 视频暂停标志
current_frame = None              # 当前帧（用于暂停时显示）
current_video_path = None         # 当前视频路径
video_version = 0                 # 视频版本号（用于刷新）
video_processing = False          # 视频处理中标志
video_stopped = False             # 视频已停止标志
analysis_results = {}             # 分析结果
prev_engagement_score = None      # 上一帧专注度分数（用于平滑）
person_history = {}               # 学生行为历史记录 {学生ID: [行为列表]}
student_details = []              # 当前帧学生详细信息
all_student_records = []          # 所有学生监测记录
cached_ai_suggestion = None       # 缓存的AI建议（视频停止后使用）

# 加载训练好的学生行为检测模型（使用最新的训练检查点）
MODEL_PATH = 'runs/detect/student_behaviour/weights/last.pt'

try:
    yolo_pose = YOLO(MODEL_PATH)
    print(f"[INFO] Loaded trained student behavior detection model from: {MODEL_PATH}")
except Exception as e:
    print(f"[ERROR] Failed to load trained model: {e}")
    print("[INFO] Falling back to YOLOv8 pose model")
    try:
        yolo_pose = YOLO('yolov8x-pose.pt')
        print("[INFO] YOLOv8 pose model loaded successfully")
    except Exception as fallback_e:
        print(f"[ERROR] Failed to load fallback model: {fallback_e}")
        yolo_pose = None

# ==================== 行为识别函数 ====================

def analyze_pose_for_behavior(keypoints, frame_height, frame_width):
    """
    根据姿态关键点分析学生行为
    
    参数：
        keypoints: 17个姿态关键点坐标和置信度
        frame_height: 帧高度
        frame_width: 帧宽度
    
    返回：
        behavior: 识别的行为类型
        confidence: 置信度
    
    支持的行为类型：
        - neutral: 正常状态
        - using_phone: 使用手机
        - writing: 书写
        - resting: 休息
        - sleeping: 睡觉
        - talking: 交谈
        - standing: 站立
        - standing_answer: 回答问题（站立）
        - head_down: 低头
        - looking_away: 走神
        - alert: 专注
    """
    behavior = "neutral"  # 默认行为
    confidence = 0.5      # 默认置信度
    
    # 关键点数量不足时返回默认值
    if len(keypoints) < 17:
        return behavior, confidence
    
    kps = keypoints
    
    # 提取关键点坐标（置信度>0.5才有效）
    nose = kps[0][:2] if kps[0][2] > 0.5 else None
    left_ear = kps[3][:2] if kps[3][2] > 0.5 else None
    right_ear = kps[4][:2] if kps[4][2] > 0.5 else None
    left_shoulder = kps[5][:2] if kps[5][2] > 0.5 else None
    right_shoulder = kps[6][:2] if kps[6][2] > 0.5 else None
    left_elbow = kps[7][:2] if kps[7][2] > 0.5 else None
    right_elbow = kps[8][:2] if kps[8][2] > 0.5 else None
    left_wrist = kps[9][:2] if kps[9][2] > 0.5 else None
    right_wrist = kps[10][:2] if kps[10][2] > 0.5 else None
    left_hip = kps[11][:2] if kps[11][2] > 0.5 else None
    right_hip = kps[12][:2] if kps[12][2] > 0.5 else None
    left_knee = kps[13][:2] if kps[13][2] > 0.5 else None
    right_knee = kps[14][:2] if kps[14][2] > 0.5 else None
    left_ankle = kps[15][:2] if kps[15][2] > 0.5 else None
    right_ankle = kps[16][:2] if kps[16][2] > 0.5 else None
    
    behaviors = []  # 存储候选行为及其置信度
    
    # 分析头部姿态
    if nose is not None and left_shoulder is not None and right_shoulder is not None:
        shoulder_center_y = (left_shoulder[1] + right_shoulder[1]) / 2
        shoulder_center_x = (left_shoulder[0] + right_shoulder[0]) / 2
        head_to_shoulder = nose[1] - shoulder_center_y  # 头部相对于肩膀的垂直位置
        head_offset_x = abs(nose[0] - shoulder_center_x)  # 头部水平偏移
        
        # 判断是否走神（头部水平偏移过大）
        if head_offset_x > 60:
            behaviors.append(("looking_away", 0.7))
        
        # 根据头部垂直位置判断状态
        if head_to_shoulder > 0 and head_to_shoulder < 50:
            behaviors.append(("head_down", 0.75))  # 低头
        elif head_to_shoulder >= 50 and head_to_shoulder <= 100:
            behaviors.append(("neutral", 0.8))     # 正常
        elif head_to_shoulder > 100:
            behaviors.append(("alert", 0.7))       # 专注
    
    # 分析手部姿态
    if left_wrist is not None and right_wrist is not None:
        avg_wrist_y = (left_wrist[1] + right_wrist[1]) / 2
        avg_wrist_x = (left_wrist[0] + right_wrist[0]) / 2
        
        # 判断是否使用手机（手腕在头部上方且靠近头部）
        if nose is not None:
            if avg_wrist_y < nose[1]:
                if abs(avg_wrist_x - nose[0]) < 70:
                    behaviors.append(("using_phone", 0.85))
        
        # 根据肘部和手腕位置判断行为
        if left_elbow is not None and right_elbow is not None:
            elbow_diff = abs(left_elbow[0] - right_elbow[0])
            wrist_diff = abs(left_wrist[0] - right_wrist[0])
            
            # 判断书写（肘部张开，手腕在身体中部）
            if elbow_diff > 100 and wrist_diff > 60:
                if avg_wrist_y > frame_height * 0.35:
                    behaviors.append(("writing", 0.85))
            # 判断交谈（肘部张开适中，手腕在胸前）
            elif elbow_diff > 70 and elbow_diff < 130:
                if avg_wrist_y < frame_height * 0.5 and avg_wrist_y > frame_height * 0.2:
                    behaviors.append(("talking", 0.75))
            
            # 判断休息（手腕在身体下半部分且靠近）
            if avg_wrist_y > frame_height * 0.5:
                if abs(left_wrist[0] - right_wrist[0]) < 50:
                    behaviors.append(("resting", 0.65))
    
    # 分析腿部姿态
    if left_hip is not None and right_hip is not None:
        hip_center_y = (left_hip[1] + right_hip[1]) / 2
        
        # 判断睡觉（膝盖靠近臀部，头部低垂）
        if left_knee is not None and right_knee is not None:
            knee_center_y = (left_knee[1] + right_knee[1]) / 2
            hip_to_knee = knee_center_y - hip_center_y
            
            if hip_to_knee < 80 and head_to_shoulder < 20:
                behaviors.append(("sleeping", 0.85))
        
        # 判断站立（臀部位置较高）
        if hip_center_y < frame_height * 0.35:
            if left_knee is not None and right_knee is not None:
                knee_center_y = (left_knee[1] + right_knee[1]) / 2
                knee_to_hip = knee_center_y - hip_center_y
                if knee_to_hip > 120:
                    behaviors.append(("standing_answer", 0.8))  # 回答问题
                else:
                    behaviors.append(("standing", 0.75))        # 普通站立
    
    # 选择置信度最高的行为
    if behaviors:
        behaviors.sort(key=lambda x: x[1], reverse=True)
        behavior, confidence = behaviors[0]
    
    return behavior, confidence

def detect_behavior(face_rect, frame, results_pose, person_index=0):
    """
    检测特定人物的行为
    
    参数：
        face_rect: 人脸矩形框
        frame: 当前帧
        results_pose: YOLO姿态检测结果
        person_index: 人物索引
    
    返回：
        behavior: 行为类型
        confidence: 置信度
    """
    height, width = frame.shape[:2]
    
    # 提取关键点数据并分析
    if results_pose[0].keypoints is not None:
        keypoints = results_pose[0].keypoints.data.cpu().numpy()
        if len(keypoints) > person_index:
            return analyze_pose_for_behavior(keypoints[person_index], height, width)
    
    return "neutral", 0.5  # 默认返回正常状态

def is_edge_detection(x, y, w, h, frame_width, frame_height):
    """
    判断是否为边缘人物（部分在画面外）
    
    参数：
        x, y, w, h: 检测框坐标和尺寸
        frame_width: 帧宽度
        frame_height: 帧高度
    
    返回：
        bool: 是否为边缘人物
    """
    margin = 10  # 边缘阈值
    
    # 检查是否有部分超出画面边界
    is_left_edge = x < margin
    is_right_edge = (x + w) > (frame_width - margin)
    is_top_edge = y < margin
    is_bottom_edge = (y + h) > (frame_height - margin)
    
    return is_left_edge or is_right_edge or is_top_edge or is_bottom_edge

def count_visible_keypoints(keypoints, conf_threshold=0.5):
    """
    计算可见关键点数量
    
    参数：
        keypoints: 17个姿态关键点坐标和置信度
        conf_threshold: 置信度阈值
    
    返回：
        int: 可见关键点数量
    """
    if keypoints is None or len(keypoints) < 17:
        return 0
    
    count = 0
    for kp in keypoints:
        if len(kp) >= 3 and kp[2] > conf_threshold:
            count += 1
    
    return count

def get_face_bbox_from_keypoints(keypoints, frame_width, frame_height, padding=20):
    """
    从姿态关键点中提取人脸区域
    
    参数：
        keypoints: 17个姿态关键点坐标和置信度
        frame_width: 帧宽度
        frame_height: 帧高度
        padding: 人脸框周围的额外填充像素
    
    返回：
        face_box: 人脸框坐标 (x, y, w, h)，如果无法提取则返回None
    """
    if keypoints is None or len(keypoints) < 17:
        return None
    
    # YOLOv8姿态关键点索引（人脸相关）
    # 0: 鼻子, 1: 左眼, 2: 右眼, 3: 左耳, 4: 右耳
    face_kp_indices = [0, 1, 2, 3, 4]
    
    face_points = []
    for idx in face_kp_indices:
        if idx < len(keypoints):
            kp = keypoints[idx]
            if len(kp) >= 3 and kp[2] > 0.5:  # 置信度大于0.5
                face_points.append((kp[0], kp[1]))
    
    if len(face_points) < 2:
        return None
    
    # 计算人脸框边界
    xs = [p[0] for p in face_points]
    ys = [p[1] for p in face_points]
    
    x_min = max(0, min(xs) - padding)
    y_min = max(0, min(ys) - padding * 1.5)  # 向上多留一些空间
    x_max = min(frame_width, max(xs) + padding)
    y_max = min(frame_height, max(ys) + padding)
    
    # 确保宽度和高度至少为30像素
    w = max(30, x_max - x_min)
    h = max(30, y_max - y_min)
    
    # 如果人脸框太小，适当扩大
    if w < 40 or h < 40:
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        w = max(w, 40)
        h = max(h, 50)
        x_min = max(0, center_x - w / 2)
        y_min = max(0, center_y - h / 2)
    
    return (int(x_min), int(y_min), int(w), int(h))

def calculate_pose_engagement(keypoints, behavior, frame_height, frame_width):
    """
    根据姿态和行为计算专注度分数
    
    参数：
        keypoints: 姿态关键点
        behavior: 行为类型
        frame_height: 帧高度
        frame_width: 帧宽度
    
    返回：
        score: 专注度分数 (0.1-1.0)
        reason: 评分原因说明
    """
    # 关键点不足时返回默认分数
    if len(keypoints) < 17:
        return 0.6, "Insufficient keypoints"
    
    kps = keypoints
    
    nose = kps[0][:2] if kps[0][2] > 0.5 else None
    left_shoulder = kps[5][:2] if kps[5][2] > 0.5 else None
    right_shoulder = kps[6][:2] if kps[6][2] > 0.5 else None
    
    score = 0.9  # 基础分数
    reason = "Focused"
    
    # 根据行为类型调整分数
    if behavior == "using_phone":
        score -= 0.4      # 玩手机严重影响专注度
        reason = "Using phone"
    elif behavior == "sleeping":
        score -= 0.5      # 睡觉专注度最低
        reason = "Sleeping"
    elif behavior == "resting":
        score -= 0.15     # 休息影响较小
        reason = "Resting"
    elif behavior == "head_down":
        score -= 0.08     # 低头轻微影响
        reason = "Head down"
    elif behavior == "looking_away":
        score -= 0.12     # 走神影响中等
        reason = "Looking away"
    elif behavior == "talking":
        score -= 0.1      # 交谈影响较小
        reason = "Talking (allowed)"
    elif behavior == "writing":
        score -= 0.05     # 书写是正常学习行为
        reason = "Writing"
    elif behavior == "standing":
        score -= 0.1      # 站立可能是分心
    elif behavior == "standing_answer":
        score -= 0.05     # 回答问题是积极行为
        reason = "Standing to answer"
    
    # 根据头部位置调整分数
    if nose is not None and left_shoulder is not None and right_shoulder is not None:
        # 中心偏移惩罚
        center_offset = abs(nose[0] - frame_width / 2) / (frame_width / 2)
        if center_offset > 0.5:
            score -= 0.1
            reason = reason + " | Off-center"
        
        # 头部低垂惩罚
        head_to_shoulder = nose[1] - (left_shoulder[1] + right_shoulder[1]) / 2
        if head_to_shoulder < 30:
            score -= 0.15
            reason = reason + " | Head down"
        elif head_to_shoulder > 100:
            score += 0.05  # 抬头给予奖励
            reason = "Alert"
    
    # 确保分数在有效范围内
    return max(0.1, min(1.0, score)), reason

# 行为类别映射（训练模型的12个类别）
BEHAVIOR_CLASSES = {
    0: 'Using_phone',
    1: 'bend',
    2: 'book',
    3: 'bow_head',
    4: 'hand-raising',
    5: 'phone',
    6: 'raise_head',
    7: 'reading',
    8: 'sleep',
    9: 'turn_head',
    10: 'upright',
    11: 'writing'
}

# 专注度映射（根据行为类型）- 增加分数差异性和动态性
BEHAVIOR_ENGAGEMENT = {
    'Using_phone': {'score': 0.15, 'status': '不专注', 'category': 'using_phone'},
    'bend': {'score': 0.45, 'status': '不专注', 'category': 'resting'},
    'book': {'score': 0.78, 'status': '专注', 'category': 'writing'},
    'bow_head': {'score': 0.40, 'status': '不专注', 'category': 'looking_away'},
    'hand-raising': {'score': 0.98, 'status': '专注', 'category': 'standing_answer'},
    'phone': {'score': 0.15, 'status': '不专注', 'category': 'using_phone'},
    'raise_head': {'score': 0.82, 'status': '专注', 'category': 'alert'},
    'reading': {'score': 0.88, 'status': '专注', 'category': 'writing'},
    'sleep': {'score': 0.08, 'status': '不专注', 'category': 'sleeping'},
    'turn_head': {'score': 0.35, 'status': '不专注', 'category': 'looking_away'},
    'upright': {'score': 0.72, 'status': '专注', 'category': 'neutral'},
    'writing': {'score': 0.90, 'status': '专注', 'category': 'writing'}
}

def process_frame(frame):
    """
    处理单帧图像，进行行为识别和专注度分析
    
    参数：
        frame: 输入帧（BGR格式）
    
    返回：
        final_frame: 处理后的帧（带标注）
        engagement_score: 平均专注度分数
        behavior: 主要行为描述
    """
    global current_engagement_scores, current_behavior_labels, all_student_records
    
    # 检查模型是否加载
    if yolo_pose is None:
        print("[ERROR] YOLOv8 model not loaded")
        return frame, 0.5, "Model not loaded"
    
    # 使用YOLOv8进行目标检测
    # 调整推理参数以平衡检测数量和质量
    # conf=0.10: 较低的置信度阈值，增加检测人数
    # iou=0.35: 适中的NMS阈值，去除重叠检测框同时保持足够检测数
    # max_det=200: 较大的检测数量限制
    # augment=False: 关闭推理增强，避免重复检测
    try:
        results = yolo_pose(frame, verbose=False, conf=0.10, iou=0.35, max_det=200, augment=False)
    except Exception as e:
        print(f"[ERROR] YOLO inference failed: {e}")
        return frame, 0.5, "Inference error"
    
    height, width = frame.shape[:2]
    
    engagement_score = 0.5
    behavior = "neutral"
    
    persons = []  # 存储检测到的所有人和行为
    
    # 处理检测结果
    if results[0].boxes is not None and len(results[0].boxes) > 0:
        boxes = results[0].boxes.data.cpu().numpy()
        
        # 先收集所有检测框信息
        detections = []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2, conf, cls = box[:6]
            cls = int(cls)
            behavior_name = BEHAVIOR_CLASSES.get(cls, 'unknown')
            x, y, w, h = int(x1), int(y1), int(x2 - x1), int(y2 - y1)
            detections.append({
                'index': i,
                'x': x, 'y': y, 'w': w, 'h': h,
                'conf': float(conf),
                'cls': cls,
                'behavior_name': behavior_name,
                'is_edge': is_edge_detection(x, y, w, h, width, height)
            })
        
        # 检测遮挡（基于IOU重叠）
        def calculate_iou(box1, box2):
            """计算两个检测框的IOU"""
            x1, y1, w1, h1 = box1['x'], box1['y'], box1['w'], box1['h']
            x2, y2, w2, h2 = box2['x'], box2['y'], box2['w'], box2['h']
            
            inter_x1 = max(x1, x2)
            inter_y1 = max(y1, y2)
            inter_x2 = min(x1 + w1, x2 + w2)
            inter_y2 = min(y1 + h1, y2 + h2)
            
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
            union_area = w1 * h1 + w2 * h2 - inter_area
            
            return inter_area / union_area if union_area > 0 else 0
        
        # 标记被遮挡的检测框
        for i, det in enumerate(detections):
            is_occluded = False
            for j, other_det in enumerate(detections):
                if i != j:
                    iou = calculate_iou(det, other_det)
                    # 如果IOU超过阈值且置信度更低，则认为被遮挡
                    if iou > 0.5 and det['conf'] < other_det['conf']:
                        is_occluded = True
                        break
            
            det['is_occluded'] = is_occluded
        
        # 处理每个检测
        for det in detections:
            x, y, w, h = det['x'], det['y'], det['w'], det['h']
            behavior_name = det['behavior_name']
            
            # 获取行为对应的专注度信息
            behavior_info = BEHAVIOR_ENGAGEMENT.get(behavior_name, {'score': 0.5, 'status': '未知', 'category': 'neutral'})
            pose_score = behavior_info['score']
            original_behavior = behavior_info['category']
            detected_behavior = behavior_name
            
            # 对边缘人物进行标记
            if det['is_edge']:
                detected_behavior = f"edge_{detected_behavior}"
            
            # 对遮挡人物进行标记（但保留检测）
            if det['is_occluded']:
                detected_behavior = f"occluded_{detected_behavior}"
            
            persons.append({
                'rect': (x, y, w, h),          # 检测框
                'face_rect': None,              # 人脸框（目标检测不需要）
                'score': pose_score,
                'behavior': detected_behavior,
                'original_behavior': original_behavior,
                'confidence': det['conf'],
                'is_edge': det['is_edge'],
                'is_occluded': det['is_occluded']  # 检测遮挡
            })

    # 行为类型映射（英文缩写用于显示）
    behavior_text_map = {
        "neutral": "Normal",
        "using_phone": "Phone",
        "writing": "Write",
        "resting": "Rest",
        "sleeping": "Sleep",
        "standing": "Stand",
        "talking": "Talk",
        "head_down": "HeadDown",
        "looking_away": "LookAway",
        "standing_answer": "StandAns",
        "alert": "Alert",
        # 训练模型的12个类别
        "Using_phone": "Phone",
        "bend": "Bend",
        "book": "Book",
        "bow_head": "Bow",
        "hand-raising": "H-Raise",
        "phone": "Phone",
        "raise_head": "Raise",
        "reading": "Read",
        "sleep": "Sleep",
        "turn_head": "Turn",
        "upright": "Up",
        "writing": "Write",
        # 边缘人物行为映射
        "edge_neutral": "Edge",
        "edge_using_phone": "Edge+Phone",
        "edge_writing": "Edge+Write",
        "edge_resting": "Edge+Rest",
        "edge_sleeping": "Edge+Sleep",
        "edge_standing": "Edge+Stand",
        "edge_talking": "Edge+Talk",
        "edge_head_down": "Edge+HD",
        "edge_looking_away": "Edge+LookAway",
        "edge_standing_answer": "Edge+Ans",
        "edge_alert": "Edge+Alert",
        # 训练模型类别的边缘映射
        "edge_Using_phone": "Edge+Phone",
        "edge_bend": "Edge+Bend",
        "edge_book": "Edge+Book",
        "edge_bow_head": "Edge+Bow",
        "edge_hand-raising": "Edge+H-Raise",
        "edge_phone": "Edge+Phone",
        "edge_raise_head": "Edge+Raise",
        "edge_reading": "Edge+Read",
        "edge_sleep": "Edge+Sleep",
        "edge_turn_head": "Edge+Turn",
        "edge_upright": "Edge+Up",
        "edge_writing": "Edge+Write"
    }
    
    # 获取原始行为（去除边缘和遮挡标记）
    def get_original_behavior(behavior):
        return behavior.replace('edge_', '').replace('occluded_', '')
    
    # 行为分类
    reminder_behaviors = ["using_phone", "sleeping", "resting", "looking_away"]  # 需要提醒的行为
    focus_behaviors = ["neutral", "head_down", "writing", "talking", "standing", "standing_answer", "alert"]  # 专注行为
    unfocus_behaviors = ["using_phone", "sleeping", "resting", "looking_away"]  # 不专注行为
    
    # 绘制检测结果并更新历史记录
    for i, person in enumerate(persons):
        # 只绘制人脸区域（从全身框中提取上半部分作为人脸区域）
        x, y, w, h = person['rect']
        
        # 从全身框中提取人脸区域（假设人脸位于上1/3区域）
        # 将框缩小到上半部分，宽度适当减小以更接近人脸大小
        face_height = h * 0.5   # 人脸高度约为全身高度的50%（增大）
        face_width = w * 0.7    # 人脸宽度约为全身宽度的70%（增大）
        face_x = x + (w - face_width) / 2  # 水平居中
        face_y = y  # 从顶部开始
        
        x, y, w, h = int(face_x), int(face_y), int(face_width), int(face_height)
        
        score = person['score']
        detected_behavior = person['behavior']
        original_behavior = person.get('original_behavior', detected_behavior)
        
        person_id = f"person_{i}"
        history_length = 5  # 历史记录长度
        
        # 更新行为历史（使用原始行为进行统计）
        if person_id not in person_history:
            person_history[person_id] = []
        person_history[person_id].append(original_behavior)
        if len(person_history[person_id]) > history_length:
            person_history[person_id] = person_history[person_id][-history_length:]
        
        # 根据历史记录确定最终行为
        if len(person_history[person_id]) >= 3:
            behavior_counts = {}
            for b in person_history[person_id]:
                behavior_counts[b] = behavior_counts.get(b, 0) + 1
            
            sorted_behaviors = sorted(behavior_counts.items(), key=lambda x: x[1], reverse=True)
            if sorted_behaviors[0][1] >= len(person_history[person_id]) * 0.6:
                final_original_behavior = sorted_behaviors[0][0]
            else:
                final_original_behavior = original_behavior
        else:
            final_original_behavior = original_behavior
        
        # 根据原始行为类型设置颜色和状态文本
        if final_original_behavior in focus_behaviors:
            color = (0, 255, 0)      # 绿色：专注
            status_text = "Focus"
        elif final_original_behavior in unfocus_behaviors:
            color = (0, 0, 255)      # 红色：不专注
            status_text = "Unfocus"
        else:
            color = (0, 255, 255)    # 黄色：未知
            status_text = "Unknown"
        
        # 简化颜色方案：正常(绿)、不正常(红)、不清楚(黄)
        # 不再根据边缘/遮挡改变颜色，只根据专注度判断
        
        # 在帧上绘制矩形框和标签
        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"ID:{i+1}", (x, y-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        cv2.putText(frame, f"{status_text}", (x, y+h+20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # 更新学生详情和记录
    global prev_engagement_score
    global student_details
    
    student_details = []
    current_frame_index = len(current_engagement_scores)
    
    for i, person in enumerate(persons):
        detected_behavior = person['behavior']
        original_behavior = person.get('original_behavior', detected_behavior)
        
        # 使用原始行为判断状态
        if original_behavior in focus_behaviors:
            status = "专注"
        elif original_behavior in unfocus_behaviors:
            status = "不专注"
        else:
            status = "未知"
        
        # 添加到当前帧学生详情（显示带标记的行为）
        student_details.append({
            'id': i + 1,
            'behavior': behavior_text_map.get(detected_behavior, detected_behavior),
            'status': status,
            'score': round(person['score'], 2),
            'is_edge': person.get('is_edge', False),
            'is_occluded': person.get('is_occluded', False)
        })
        
        # 添加到完整记录（用于导出）
        all_student_records.append({
            'frame_index': current_frame_index,
            'student_id': i + 1,
            'behavior': detected_behavior,
            'original_behavior': original_behavior,
            'behavior_text': behavior_text_map.get(detected_behavior, detected_behavior),
            'status': status,
            'score': round(person['score'], 2),
            'is_edge': person.get('is_edge', False),
            'is_occluded': person.get('is_occluded', False)
        })
    
    # 计算平均专注度（带平滑处理）
    if len(persons) > 0:
        raw_score = sum(p['score'] for p in persons) / len(persons)
        
        # 指数平滑处理（降低平滑系数，使分数更敏感）
        if prev_engagement_score is not None:
            engagement_score = 0.4 * prev_engagement_score + 0.6 * raw_score
        else:
            engagement_score = raw_score
        
        prev_engagement_score = engagement_score
        
        # 统计需要提醒的人数
        reminder_count = sum(1 for p in persons if p['behavior'] in reminder_behaviors)
        behavior = f"{reminder_count} need reminder"
    else:
        engagement_score = 0.5
        behavior = "No people"
        prev_engagement_score = None
    
    # 计算需要提醒的比例
    reminder_count = sum(1 for p in persons if p['behavior'] in reminder_behaviors) if len(persons) > 0 else 0
    need_reminder = f"{reminder_count}/{len(persons)}" if len(persons) > 0 else "0/0"
    reminder_color = (0, 0, 255) if reminder_count > 0 else (0, 255, 0)
    
    # 在帧上添加统计信息
    cv2.putText(frame, f"People: {len(persons)} | Engagement: {engagement_score:.2f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(frame, f"Need Reminder: {need_reminder}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, reminder_color, 2)
    
    final_frame = frame
    
    # 更新全局状态
    current_engagement_scores.append(engagement_score)
    current_behavior_labels.append(behavior)
    
    # 限制历史记录长度
    if len(current_engagement_scores) > 500:
        current_engagement_scores = current_engagement_scores[-500:]
        current_behavior_labels = current_behavior_labels[-500:]
    
    return final_frame, engagement_score, behavior

def generate_frames(video_path):
    """
    生成视频帧流（用于实时视频分析）
    
    参数：
        video_path: 视频文件路径
    
    返回：
        帧流生成器
    """
    global video_paused, current_frame, video_processing, person_history, video_stopped, cached_ai_suggestion
    print(f"[DEBUG] Opening video file: {video_path}")
    cap = cv2.VideoCapture(video_path)
    
    # 重置视频停止标志和缓存
    video_stopped = False
    cached_ai_suggestion = None
    
    # 检查视频是否成功打开
    if not cap.isOpened():
        print(f"[ERROR] Failed to open video file: {video_path}")
        return
    
    frame_count = 0
    video_processing = True
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_delay = 1.0 / fps
    print(f"[DEBUG] Video FPS: {fps}, frame delay: {frame_delay}")
    
    while cap.isOpened():
        # 暂停时循环发送当前帧
        while video_paused:
            if current_frame is not None:
                try:
                    ret, buffer = cv2.imencode('.jpg', current_frame)
                    if ret:
                        frame_bytes = buffer.tobytes()
                        yield (b'--frame\r\n'
                               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                    # 控制暂停时的帧率，避免重影
                    time.sleep(0.05)
                except Exception as e:
                    print(f"Frame encoding error during pause: {e}")
                    time.sleep(0.05)
            else:
                time.sleep(0.05)
            continue
        
        # 读取帧
        success, frame = cap.read()
        if not success:
            break
        
        frame_count += 1
        
        try:
            processed_frame, _, _ = process_frame(frame)
            current_frame = processed_frame
        except Exception as e:
            print(f"Frame processing error: {e}")
            continue
        
        # 编码并发送帧
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        
        time.sleep(frame_delay * 0.5)  # 控制帧率
    
    cap.release()
    video_processing = False
    video_stopped = True  # 标记视频已停止
    person_history = {}  # 清理历史记录

# ==================== Flask路由 ====================

@app.route('/')
def index():
    """主页路由：返回Web界面"""
    return render_template('index.html')

@app.route('/student_details')
def get_student_details():
    """获取当前帧学生详情"""
    global student_details
    return jsonify(student_details)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """提供上传文件的访问"""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/upload', methods=['POST'])
def upload_file():
    """处理文件上传"""
    global current_engagement_scores, current_behavior_labels, analysis_results, current_video_path, video_version, prev_engagement_score, all_student_records, video_stopped, cached_ai_suggestion
    
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    filename = file.filename
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)
    
    # 重置状态
    current_engagement_scores = []
    current_behavior_labels = []
    all_student_records = []
    current_video_path = file_path
    video_version += 1
    prev_engagement_score = None
    video_stopped = False  # 重置视频停止标志
    cached_ai_suggestion = None  # 清空缓存
    
    # 清理之前的人脸检测缓存
    if hasattr(process_frame, "prev_face"):
        delattr(process_frame, "prev_face")
    
    # 判断文件类型
    file_ext = filename.lower().split('.')[-1]
    if file_ext in ['jpg', 'jpeg', 'png', 'bmp']:
        result = analyze_image(file_path)
        return jsonify({'type': 'image', 'result': result})
    else:
        return jsonify({'type': 'video', 'message': 'Video uploaded successfully', 'file_path': file_path, 'version': video_version})

def analyze_image(image_path):
    """分析单张图片"""
    global analysis_results, current_engagement_scores, current_behavior_labels, video_stopped, cached_ai_suggestion
    
    # 重置状态
    current_engagement_scores = []
    current_behavior_labels = []
    video_stopped = False
    cached_ai_suggestion = None
    
    frame = cv2.imread(image_path)
    if frame is None:
        return {'error': 'Failed to read image'}
    
    processed_frame, engagement_score, behavior = process_frame(frame)
    
    output_filename = 'annotated_' + os.path.basename(image_path)
    output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
    cv2.imwrite(output_path, processed_frame)
    
    # 生成友好报告
    behavior_counts = {}
    for b in current_behavior_labels:
        behavior_counts[b] = behavior_counts.get(b, 0) + 1
    
    analysis_results = generate_friendly_report(engagement_score, behavior_counts)
    analysis_results['annotated_image'] = '/uploads/' + output_filename
    
    return analysis_results

@app.route('/video_feed')
def video_feed():
    """视频流路由"""
    # 从查询参数获取版本号（用于刷新缓存）
    version = request.args.get('v', '')
    # 使用当前视频路径
    global current_video_path
    print(f"[DEBUG] video_feed called with version: {version}, current_video_path: {current_video_path}")
    
    if current_video_path is None:
        print("[ERROR] No video uploaded")
        return jsonify({'error': 'No video uploaded'}), 400
    
    if not os.path.exists(current_video_path):
        print(f"[ERROR] Video file not found: {current_video_path}")
        return jsonify({'error': 'Video file not found'}), 404
    
    return Response(generate_frames(current_video_path),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/toggle_pause')
def toggle_pause():
    """切换视频暂停状态"""
    global video_paused
    video_paused = not video_paused
    return jsonify({'paused': video_paused})

@app.route('/engagement_data')
def engagement_data():
    """获取专注度数据（用于图表）"""
    return jsonify({'scores': current_engagement_scores, 'behaviors': current_behavior_labels})

@app.route('/analysis_results')
def get_analysis_results():
    """获取分析结果"""
    behavior_counts = {}
    for behavior in current_behavior_labels:
        behavior_counts[behavior] = behavior_counts.get(behavior, 0) + 1
    
    avg_engagement = sum(current_engagement_scores) / len(current_engagement_scores) if current_engagement_scores else 0
    
    result = generate_friendly_report(avg_engagement, behavior_counts)
    
    return jsonify(result)

def generate_friendly_report(avg_engagement, behavior_counts):
    """
    生成友好的中文报告
    
    参数：
        avg_engagement: 平均专注度
        behavior_counts: 行为统计
    
    返回：
        格式化的报告字典
    """
    import time
    
    # 行为类型中文映射
    behavior_text_map = {
        "neutral": "正常",
        "using_phone": "玩手机",
        "writing": "书写",
        "resting": "休息",
        "sleeping": "睡觉",
        "talking": "交谈",
        "standing": "站立",
        "standing_answer": "回答问题",
        "head_down": "低头",
        "looking_away": "走神",
        "alert": "专注"
    }
    
    total_frames = sum(behavior_counts.values())
    
    # 判断专注等级
    if avg_engagement >= 0.8:
        engagement_level = "高"
        engagement_desc = "课堂整体表现优秀，学生专注度很高！"
    elif avg_engagement >= 0.6:
        engagement_level = "中高"
        engagement_desc = "课堂表现良好，学生整体比较专注。"
    elif avg_engagement >= 0.5:
        engagement_level = "中等"
        engagement_desc = "课堂表现一般，建议适当增加互动。"
    else:
        engagement_level = "较低"
        engagement_desc = "课堂专注度较低，建议关注学生状态，采取相应措施。"
    
    # 行为详情列表
    behavior_details = []
    for behavior, count in behavior_counts.items():
        if count > 0:
            percentage = (count / total_frames) * 100 if total_frames > 0 else 0
            behavior_details.append({
                "行为": behavior_text_map.get(behavior, behavior),
                "次数": count,
                "占比": f"{percentage:.1f}%"
            })
    
    # 计算需要关注的行为数量
    need_reminder_count = behavior_counts.get('using_phone', 0) + behavior_counts.get('sleeping', 0) + behavior_counts.get('resting', 0) + behavior_counts.get('looking_away', 0)
    reminder_rate = (need_reminder_count / total_frames) * 100 if total_frames > 0 else 0
    
    # 学生个人统计
    student_statistics = {}
    for record in all_student_records:
        student_id = record['student_id']
        if student_id not in student_statistics:
            student_statistics[student_id] = {
                'total_count': 0,
                'focus_count': 0,
                'unfocus_count': 0,
                'focus_rate': 0,
                'unfocus_rate': 0,
                'records': []
            }
        student_statistics[student_id]['total_count'] += 1
        if record['status'] == '专注':
            student_statistics[student_id]['focus_count'] += 1
        elif record['status'] == '不专注':
            student_statistics[student_id]['unfocus_count'] += 1
        student_statistics[student_id]['records'].append(record)
    
    # 计算比率
    for student_id, stats in student_statistics.items():
        if stats['total_count'] > 0:
            stats['focus_rate'] = f"{(stats['focus_count'] / stats['total_count']) * 100:.1f}%"
            stats['unfocus_rate'] = f"{(stats['unfocus_count'] / stats['total_count']) * 100:.1f}%"
    
    # 生成学生摘要
    student_summary = []
    for student_id, stats in sorted(student_statistics.items()):
        student_summary.append({
            "学生ID": student_id,
            "监测次数": stats['total_count'],
            "专注次数": stats['focus_count'],
            "专注占比": stats['focus_rate'],
            "不专注次数": stats['unfocus_count'],
            "不专注占比": stats['unfocus_rate']
        })
    
    # 生成建议
    suggestions = []
    if behavior_counts.get('using_phone', 0) > total_frames * 0.1:
        suggestions.append("📱 建议提醒学生减少使用手机")
    if behavior_counts.get('sleeping', 0) > total_frames * 0.05:
        suggestions.append("😴 建议关注睡觉的学生，了解原因")
    if behavior_counts.get('looking_away', 0) > total_frames * 0.15:
        suggestions.append("👀 建议增加课堂互动，吸引学生注意力")
    if avg_engagement >= 0.8:
        suggestions.append("🎉 继续保持！课堂氛围很好")
    
    # 构建报告
    friendly_report = {
        "📅 分析日期": time.strftime("%Y年%m月%d日 %H:%M:%S", time.localtime()),
        "📊 分析概况": {
            "监测时长": f"{total_frames} 帧",
            "平均专注度": f"{avg_engagement * 100:.1f}%",
            "专注等级": engagement_level,
            "整体评价": engagement_desc
        },
        "👥 学生行为统计": behavior_details,
        "⚠️ 需要关注": {
            "需提醒次数": need_reminder_count,
            "提醒占比": f"{reminder_rate:.1f}%"
        },
        "👤 学生个人统计": student_summary,
        "📝 详细监测记录": all_student_records,
        "💡 建议": suggestions if suggestions else ["整体表现不错，继续保持！"]
    }
    
    return friendly_report

# ==================== AI服务路由 ====================

@app.route('/ai_status')
def ai_status():
    """检查AI服务状态"""
    if not AI_AVAILABLE:
        return jsonify({
            'available': False,
            'provider': None,
            'message': 'AI模块未安装'
        })
    return jsonify(ai_provider.get_current_status())

@app.route('/ai_providers')
def ai_providers():
    """获取所有支持的AI服务提供者"""
    providers = []
    for key in ai_provider.get_all_providers():
        info = ai_provider.get_provider_info(key)
        providers.append({
            'key': key,
            'name': info.get('name'),
            'description': info.get('description'),
            'config_fields': info.get('config_fields', [])
        })
    return jsonify(providers)

@app.route('/ai_select_provider', methods=['POST'])
def ai_select_provider():
    """选择AI服务提供者"""
    data = request.json
    provider = data.get('provider')
    config = data.get('config', {})
    
    if ai_provider.register_service(provider, config):
        if ai_provider.select_service(provider):
            return jsonify({
                'success': True,
                'message': f'已切换到 {ai_provider.get_provider_info(provider).get("name")}'
            })
        return jsonify({'success': False, 'message': '服务注册成功，但无法选择'}), 500
    return jsonify({'success': False, 'message': '不支持的服务提供者'}), 400

@app.route('/ai_report')
def get_ai_report():
    """获取AI生成的智能分析报告"""
    if not AI_AVAILABLE:
        return jsonify({'error': 'AI模块未安装'}), 503
    
    if not ai_provider.is_available():
        return jsonify({
            'error': 'AI服务不可用，请检查配置',
            'details': ai_provider.get_current_status()
        }), 503
    
    # 收集分析数据
    behavior_counts = {}
    for behavior in current_behavior_labels:
        behavior_counts[behavior] = behavior_counts.get(behavior, 0) + 1
    
    avg_engagement = sum(current_engagement_scores) / len(current_engagement_scores) if current_engagement_scores else 0
    
    # 统计学生数据
    student_statistics = {}
    for record in all_student_records:
        student_id = record['student_id']
        if student_id not in student_statistics:
            student_statistics[student_id] = {'total': 0, 'focus': 0, 'unfocus': 0}
        student_statistics[student_id]['total'] += 1
        if record['status'] == '专注':
            student_statistics[student_id]['focus'] += 1
        elif record['status'] == '不专注':
            student_statistics[student_id]['unfocus'] += 1
    
    student_summary = []
    for sid, stats in sorted(student_statistics.items()):
        student_summary.append({
            '学生ID': sid,
            '专注次数': stats['focus'],
            '不专注次数': stats['unfocus'],
            '专注占比': f"{(stats['focus']/stats['total']*100):.1f}%" if stats['total'] > 0 else "0%",
            '不专注占比': f"{(stats['unfocus']/stats['total']*100):.1f}%" if stats['total'] > 0 else "0%"
        })
    
    # 调用AI生成报告
    report = ai_provider.generate_report({
        'avg_engagement': avg_engagement,
        'total_frames': len(current_engagement_scores),
        'student_count': len(student_statistics),
        'behavior_counts': behavior_counts,
        'student_summary': student_summary
    })
    
    return jsonify({
        'report': report,
        'status': ai_provider.get_current_status()
    })

@app.route('/ai_suggestion')
def get_ai_suggestion():
    """获取AI实时建议"""
    global cached_ai_suggestion
    
    if not AI_AVAILABLE:
        return jsonify({'error': 'AI模块未安装'}), 503
    
    if not ai_provider.is_available():
        return jsonify({
            'error': 'AI服务不可用',
            'details': ai_provider.get_current_status()
        }), 503
    
    # 如果视频已停止且有缓存的建议，直接返回缓存
    if video_stopped and cached_ai_suggestion:
        return jsonify({
            'suggestion': cached_ai_suggestion['suggestion'],
            'current_state': cached_ai_suggestion['current_state'],
            'status': ai_provider.get_current_status(),
            'cached': True
        })
    
    # 获取最近的专注度数据
    avg_engagement = sum(current_engagement_scores[-10:]) / len(current_engagement_scores[-10:]) if current_engagement_scores else 0
    
    # 统计需要关注的行为
    reminder_behaviors = ["using_phone", "sleeping", "resting", "looking_away"]
    recent_behaviors = current_behavior_labels[-20:] if current_behavior_labels else []
    
    need_attention = sum(1 for b in recent_behaviors if any(rb in b for rb in reminder_behaviors))
    
    # 构建当前状态
    current_state = {
        'student_count': len(student_details),
        'engagement': avg_engagement,
        'need_attention': need_attention,
        'main_issues': ', '.join([b for b in recent_behaviors if any(rb in b for rb in reminder_behaviors)])[:100]
    }
    
    # 获取AI建议
    suggestion = ai_provider.get_suggestion(current_state)
    
    # 缓存建议（用于视频停止后）
    cached_ai_suggestion = {
        'suggestion': suggestion,
        'current_state': current_state
    }
    
    return jsonify({
        'suggestion': suggestion,
        'current_state': current_state,
        'status': ai_provider.get_current_status(),
        'cached': False
    })

@app.route('/ai_query', methods=['POST'])
def ai_query():
    """自然语言查询"""
    if not AI_AVAILABLE:
        return jsonify({'error': 'AI模块未安装'}), 503
    
    if not ai_provider.is_available():
        return jsonify({
            'error': 'AI服务不可用',
            'details': ai_provider.get_current_status()
        }), 503
    
    data = request.json
    query = data.get('query', '')
    
    if not query:
        return jsonify({'error': '查询内容不能为空'}), 400
    
    # 收集上下文数据
    behavior_counts = {}
    for behavior in current_behavior_labels:
        behavior_counts[behavior] = behavior_counts.get(behavior, 0) + 1
    
    avg_engagement = sum(current_engagement_scores) / len(current_engagement_scores) if current_engagement_scores else 0
    
    student_statistics = {}
    for record in all_student_records:
        student_id = record['student_id']
        if student_id not in student_statistics:
            student_statistics[student_id] = {'total': 0, 'focus': 0, 'unfocus': 0}
        student_statistics[student_id]['total'] += 1
        if record['status'] == '专注':
            student_statistics[student_id]['focus'] += 1
        elif record['status'] == '不专注':
            student_statistics[student_id]['unfocus'] += 1
    
    student_summary = []
    for sid, stats in sorted(student_statistics.items()):
        student_summary.append({
            '学生ID': sid,
            '专注占比': f"{(stats['focus']/stats['total']*100):.1f}%" if stats['total'] > 0 else "0%",
            '不专注占比': f"{(stats['unfocus']/stats['total']*100):.1f}%" if stats['total'] > 0 else "0%"
        })
    
    context = {
        'avg_engagement': f"{avg_engagement*100:.1f}%",
        'total_frames': len(current_engagement_scores),
        'student_count': len(student_statistics),
        'behavior_distribution': behavior_counts,
        'student_summary': student_summary
    }
    
    # 调用AI查询
    answer = ai_provider.query(query, context)
    
    return jsonify({
        'answer': answer,
        'query': query,
        'context': context,
        'status': ai_provider.get_current_status()
    })

@app.route('/ai_chat', methods=['POST'])
def ai_chat():
    """
    AI通用聊天接口（可回答任何问题，不限于监测内容）
    
    支持的问题类型：
    - 教育相关：学习方法、教学技巧、教育理念
    - 技术问题：编程、数据分析、软件使用
    - 知识问答：科学、历史、文化、常识
    - 创意内容：写作、故事、诗歌
    - 实用建议：生活技巧、时间管理、健康建议
    - 其他任何问题
    """
    if not AI_AVAILABLE:
        return jsonify({'error': 'AI模块未安装'}), 503
    
    if not ai_provider.is_available():
        return jsonify({
            'error': 'AI服务不可用',
            'details': ai_provider.get_current_status()
        }), 503
    
    data = request.json
    question = data.get('question', '')
    
    if not question:
        return jsonify({'error': '问题内容不能为空'}), 400
    
    # 调用AI通用问答
    answer = ai_provider.general_query(question)
    
    return jsonify({
        'answer': answer,
        'question': question,
        'status': ai_provider.get_current_status()
    })

# ==================== 启动应用 ====================

if __name__ == '__main__':
    app.run(debug=True)