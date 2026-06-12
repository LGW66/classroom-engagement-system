"""
YOLOv8 学生行为检测模型训练脚本
数据集来源: Roboflow - Student Behaviour Detection
"""

import os
import shutil

# 设置环境变量解决OpenMP冲突
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# 禁用MKL多线程，避免内存问题
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

from ultralytics import YOLO

# 数据集配置
DATA_DIR = "tupian"
MODEL_NAME = "yolov8x.pt"  # 使用YOLOv8x作为预训练模型
OUTPUT_DIR = "runs/detect"  # YOLOv8检测任务默认输出目录

def prepare_dataset():
    """准备数据集，确保目录结构正确"""
    # 创建验证集目录
    val_images_dir = os.path.join(DATA_DIR, "valid", "images")
    val_labels_dir = os.path.join(DATA_DIR, "valid", "labels")
    
    os.makedirs(val_images_dir, exist_ok=True)
    os.makedirs(val_labels_dir, exist_ok=True)
    
    # 检查验证集是否已经存在数据
    if os.listdir(val_images_dir):
        print(f"✅ 验证集已存在，跳过数据抽取")
        return
    
    # 从训练集中抽取部分数据作为验证集（10%）
    train_images_dir = os.path.join(DATA_DIR, "train", "images")
    train_labels_dir = os.path.join(DATA_DIR, "train", "labels")
    
    if os.path.exists(train_images_dir):
        images = [f for f in os.listdir(train_images_dir) if f.endswith(".jpg")]
        # 抽取10%作为验证集
        val_count = max(1, len(images) // 10)
        
        for i, img_name in enumerate(images[:val_count]):
            # 移动图片
            src_img = os.path.join(train_images_dir, img_name)
            dst_img = os.path.join(val_images_dir, img_name)
            shutil.move(src_img, dst_img)
            
            # 移动标签
            label_name = img_name.replace(".jpg", ".txt")
            src_label = os.path.join(train_labels_dir, label_name)
            dst_label = os.path.join(val_labels_dir, label_name)
            if os.path.exists(src_label):
                shutil.move(src_label, dst_label)
        
        print(f"已抽取 {val_count} 张图片作为验证集")

def update_data_yaml():
    """更新数据配置文件"""
    yaml_content = """
path: ./tupian
train: train/images
val: valid/images
test: test/images

nc: 12
names: ['Using_phone', 'bend', 'book', 'bow_head', 'hand-raising', 'phone', 'raise_head', 'reading', 'sleep', 'turn_head', 'upright', 'writing']

roboflow:
  workspace: mywork-lkwz4
  project: student-behaviour-detection-neazg
  version: 6
  license: CC BY 4.0
  url: https://universe.roboflow.com/mywork-lkwz4/student-behaviour-detection-neazg/dataset/6
"""
    with open(os.path.join(DATA_DIR, "data.yaml"), "w", encoding="utf-8") as f:
        f.write(yaml_content.strip())
    print("已更新数据配置文件")

def train_model():
    """训练YOLOv8模型"""
    print("🚀 开始训练YOLOv8学生行为检测模型...")
    
    # 训练参数
    # 自动检测GPU，如果有GPU则使用GPU，否则使用CPU
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    
    # 根据GPU内存调整batch size
    batch_size = 8
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory
        if gpu_memory > 8 * 1024**3:
            batch_size = 16
        elif gpu_memory > 4 * 1024**3:
            batch_size = 8
        else:
            batch_size = 4
    
    # 检查是否存在之前的训练检查点
    checkpoint_dir = os.path.join(OUTPUT_DIR, "student_behaviour", "weights")
    last_checkpoint_path = os.path.join(checkpoint_dir, "last.pt")
    best_checkpoint_path = os.path.join(checkpoint_dir, "best.pt")
    
    resume_path = None
    model_path = MODEL_NAME  # 默认使用预训练模型
    
    if os.path.exists(checkpoint_dir):
        # 优先检查 last.pt（用于恢复中断的训练）
        if os.path.exists(last_checkpoint_path):
            resume_path = last_checkpoint_path
            model_path = last_checkpoint_path
            print(f"📂 发现训练检查点: {last_checkpoint_path}")
            print(f"🔄 将从检查点恢复训练...")
        # 其次检查 best.pt（用于微调）
        elif os.path.exists(best_checkpoint_path):
            model_path = best_checkpoint_path
            print(f"📂 发现最佳模型: {best_checkpoint_path}")
            print(f"🔄 将在最佳模型基础上微调...")
    
    # 加载模型
    model = YOLO(model_path)
    
    print(f"📱 使用设备: {'GPU (CUDA)' if torch.cuda.is_available() else 'CPU'}")
    print(f"📊 GPU内存: {gpu_memory / 1024**3:.2f} GB")
    print(f"📦 使用批次大小: {batch_size}")
    
    # 设置训练参数
    if resume_path:
        # 恢复训练：使用之前的参数继续
        print(f"🔧 恢复训练...")
        epochs_to_train = 30
        lr = 0.0001
    elif model_path == best_checkpoint_path:
        # 微调训练：使用较小的学习率
        print(f"🔧 微调训练...")
        epochs_to_train = 30
        lr = 0.0001
    else:
        # 新训练
        print(f"🔧 新训练...")
        epochs_to_train = 50
        lr = 0.01
    
    results = model.train(
        data=os.path.join(DATA_DIR, "data.yaml"),
        epochs=epochs_to_train,  # 训练轮数
        batch=batch_size,       # 批次大小
        imgsz=640,              # 输入图像大小
        device=device,          # 使用GPU或CPU
        workers=2,              # 数据加载线程数（减少内存使用）
        lr0=lr,                 # 初始学习率
        momentum=0.937,         # 动量
        weight_decay=0.0005,    # 权重衰减
        warmup_epochs=3,        # 热身轮数
        augment=True,           # 启用数据增强
        flipud=0.5,             # 上下翻转概率
        fliplr=0.5,             # 左右翻转概率
        mosaic=1.0,             # 马赛克增强概率
        mixup=0.0,              # 禁用MixUp（减少内存使用）
        copy_paste=0.0,         # 禁用Copy-Paste（减少内存使用）
        name="student_behaviour",  # 实验名称
        exist_ok=True,          # 如果目录已存在则覆盖
        verbose=True,           # 详细输出
        resume=resume_path is not None  # 如果有检查点则恢复训练
    )
    
    print("✅ 训练完成！")
    print(f"📊 训练结果保存在: {results.save_dir}")
    
    return results

def evaluate_model():
    """评估训练好的模型"""
    print("📈 评估模型性能...")
    
    # 加载训练好的模型
    model_path = os.path.join(OUTPUT_DIR, "student_behaviour", "weights", "best.pt")
    model = YOLO(model_path)
    
    # 在测试集上评估
    results = model.val(
        data=os.path.join(DATA_DIR, "data.yaml"),
        split="test",           # 使用测试集评估
        imgsz=640,
        device="auto"
    )
    
    print(f"✅ 评估完成！")
    print(f"📊 mAP@0.5: {results.box.map50:.4f}")
    print(f"📊 mAP@0.5:0.95: {results.box.map:.4f}")
    
    return results

def export_model():
    """导出模型供项目使用"""
    print("📦 导出模型...")
    
    # 加载训练好的模型
    model_path = os.path.join(OUTPUT_DIR, "student_behaviour", "weights", "best.pt")
    model = YOLO(model_path)
    
    # 导出为PyTorch格式
    export_path = model.export(format="pt")
    print(f"✅ 模型已导出到: {export_path}")
    
    # 复制到项目根目录
    target_path = os.path.join(os.path.dirname(__file__), "yolov8x-behaviour.pt")
    shutil.copy(export_path, target_path)
    print(f"✅ 模型已复制到项目根目录: {target_path}")

if __name__ == "__main__":
    try:
        # 准备数据集
        prepare_dataset()
        
        # 更新配置文件
        update_data_yaml()
        
        # 训练模型
        train_model()
        
        # 评估模型
        evaluate_model()
        
        # 导出模型
        export_model()
        
        print("\n🎉 所有任务完成！")
        print("📌 训练好的模型已保存为: yolov8x-behaviour.pt")
        print("📌 可以在 app.py 中使用新模型替换原来的 yolov8x-pose.pt")
        
    except Exception as e:
        print(f"❌ 训练过程中发生错误: {e}")
        import traceback
        traceback.print_exc()
