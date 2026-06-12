"""
YOLOv8 学生行为检测模型测试脚本
用于测试训练好的模型效果
"""

import os
import glob
from ultralytics import YOLO

# 设置环境变量解决OpenMP冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 模型路径
MODEL_PATH = "runs/detect/student_behaviour/weights/best.pt"

# 测试图片目录
TEST_IMAGE_DIR = "tupian/test/images"

# 输出目录
OUTPUT_DIR = "test_results"

def test_model():
    """测试训练好的模型"""
    print("🚀 开始测试模型效果...")
    
    # 加载训练好的模型
    model = YOLO(MODEL_PATH)
    print(f"📦 已加载模型: {MODEL_PATH}")
    
    # 获取测试图片列表
    test_images = glob.glob(os.path.join(TEST_IMAGE_DIR, "*.jpg"))
    print(f"📊 发现 {len(test_images)} 张测试图片")
    
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 测试前5张图片
    test_images = test_images[:5]
    
    # 对每张图片进行推理
    for i, img_path in enumerate(test_images):
        print(f"\n📷 测试图片 {i+1}/{len(test_images)}: {os.path.basename(img_path)}")
        
        # 执行推理（调整参数以增加检测数量）
        # conf=0.20: 降低置信度阈值，增加检测数量
        # iou=0.45: 降低NMS阈值，保留更多检测框
        # max_det=100: 增加最大检测数量
        results = model(img_path, conf=0.20, iou=0.45, max_det=100)
        
        # 保存检测结果图片
        result = results[0]
        save_path = os.path.join(OUTPUT_DIR, f"result_{i+1}.jpg")
        result.save(filename=save_path)
        print(f"✅ 检测结果已保存到: {save_path}")
        
        # 打印检测结果
        print("📋 检测到的目标:")
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            print(f"  - {class_name}: {confidence:.2f}")
    
    print("\n🎉 测试完成！")
    print(f"📌 测试结果保存在: {OUTPUT_DIR}")
    
    # 打印类别列表
    print("\n📋 模型支持的行为类别:")
    for idx, name in model.names.items():
        print(f"  {idx}: {name}")

if __name__ == "__main__":
    test_model()
