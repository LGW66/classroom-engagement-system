# 课堂学生行为监测系统

## 项目概述

本系统基于YOLOv8深度学习模型，实现课堂学生行为的实时监测与专注度分析。系统能够识别学生的12种行为类型，并计算整体专注度分数。

### 功能特点

- 🎯 **行为识别**：支持12种学生行为识别（玩手机、书写、阅读、睡觉等）
- 📊 **专注度分析**：实时计算学生专注度分数
- 🎬 **视频分析**：支持实时视频流分析
- 🖼️ **图片分析**：支持单张图片分析
- 🤖 **AI助手**：集成AI服务，支持智能问答和建议生成
- 📱 **Web界面**：提供友好的可视化界面

---

## 项目结构

```
classroom_engagement/
├── app.py              # Flask后端主应用
├── train_model.py      # 模型训练脚本
├── test_model.py       # 模型测试脚本
├── ai_provider.py      # AI服务抽象层
├── requirements.txt    # 环境依赖配置
├── README.md           # 项目说明文档
├── templates/          # 前端模板
│   └── index.html      # Web界面
├── tupian/             # 数据集目录
│   ├── train/          # 训练集
│   ├── valid/          # 验证集
│   ├── test/           # 测试集
│   └── data.yaml       # 数据集配置
├── runs/               # 训练结果目录
│   └── detect/
│       └── student_behaviour/
│           └── weights/
│               ├── best.pt   # 最佳模型
│               └── last.pt   # 最新检查点
└── test_results/       # 测试结果输出
```

---

## 1. 环境搭建

### 1.1 硬件要求

| 配置项 | 推荐配置 | 最低配置 |
|--------|----------|----------|
| CPU | Intel i7-10700+ | Intel i5-8400+ |
| GPU | NVIDIA RTX 3060+ (6GB+) | NVIDIA GTX 1060+ (6GB+) |
| 内存 | 16GB+ | 8GB+ |
| 显存 | 6GB+ | 4GB+ |

### 1.2 软件环境

| 软件 | 版本 | 说明 |
|------|------|------|
| Python | 3.10+ | 编程语言 |
| CUDA | 11.8+ | GPU加速（推荐） |
| PyTorch | 2.3+ | 深度学习框架 |

### 1.3 安装步骤

```bash
# 1. 克隆项目
cd d:\TRAxiangmu\classroom_engagement

# 2. 创建虚拟环境（可选但推荐）
python -m venv venv
venv\Scripts\activate  # Windows

# 3. 安装依赖
pip install -r requirements.txt

# 4. 验证安装
python -c "import ultralytics; print('YOLOv8 installed successfully')"
```

---

## 2. 数据集说明

### 2.1 数据集结构

```
tupian/
├── train/
│   ├── images/     # 训练图像（约2000张）
│   └── labels/     # 训练标签（YOLO格式）
├── valid/
│   ├── images/     # 验证图像（约300张）
│   └── labels/     # 验证标签
├── test/
│   ├── images/     # 测试图像（约100张）
│   └── labels/     # 测试标签
└── data.yaml       # 数据集配置文件
```

### 2.2 行为类别

| 类别ID | 类别名称 | 专注度 | 说明 |
|--------|----------|--------|------|
| 0 | Using_phone | 不专注 | 使用手机 |
| 1 | bend | 不专注 | 弯腰 |
| 2 | book | 专注 | 看书 |
| 3 | bow_head | 不专注 | 低头 |
| 4 | hand-raising | 专注 | 举手 |
| 5 | phone | 不专注 | 手机 |
| 6 | raise_head | 专注 | 抬头 |
| 7 | reading | 专注 | 阅读 |
| 8 | sleep | 不专注 | 睡觉 |
| 9 | turn_head | 不专注 | 转头 |
| 10 | upright | 专注 | 坐直 |
| 11 | writing | 专注 | 书写 |

---

## 3. 模型训练

### 3.1 训练命令

```bash
# 方式一：运行训练脚本
python train_model.py

# 方式二：使用YOLO CLI（高级用户）
yolo detect train \
    data=tupian/data.yaml \
    model=yolov8x.pt \
    epochs=50 \
    batch=8 \
    imgsz=640 \
    name=student_behaviour
```

### 3.2 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| epochs | 50 | 训练轮数 |
| batch | 自动检测 | 批次大小（根据GPU显存自动调整） |
| imgsz | 640 | 输入图像尺寸 |
| lr0 | 0.01 | 初始学习率 |
| device | auto | 训练设备（GPU/CPU） |
| resume | 自动 | 是否从检查点恢复训练 |

### 3.3 训练输出

训练完成后，模型保存在 `runs/detect/student_behaviour/weights/` 目录下：

- `best.pt`：验证集表现最佳的模型
- `last.pt`：最后一轮训练的模型

---

## 4. 模型测试

### 4.1 测试脚本

```bash
# 运行测试脚本
python test_model.py
```

### 4.2 测试输出

测试结果保存在 `test_results/` 目录下，包含：
- 检测结果图像（带标注框）
- 检测到的行为类别和置信度

---

## 5. 系统部署

### 5.1 启动后端服务

```bash
# 开发模式运行
python app.py

# 生产模式运行（推荐使用Gunicorn）
pip install gunicorn
gunicorn -w 4 app:app
```

### 5.2 访问系统

启动后，在浏览器中访问：`http://127.0.0.1:5000`

### 5.3 API接口说明

| 接口 | 方法 | 说明 |
|------|------|------|
| `/` | GET | 主页 |
| `/upload` | POST | 上传图片/视频 |
| `/video_feed` | GET | 视频流 |
| `/ai_suggestion` | GET | 获取AI建议 |
| `/ai_report` | GET | 获取分析报告 |
| `/ai_chat` | POST | AI通用问答 |
| `/analysis_results` | GET | 获取分析结果 |

### 5.4 使用示例

#### 上传图片分析
```bash
curl -X POST http://localhost:5000/upload \
  -F "file=@test_image.jpg"
```

#### AI通用问答
```bash
curl -X POST http://localhost:5000/ai_chat \
  -H "Content-Type: application/json" \
  -d '{"question": "如何提高学生课堂专注度？"}'
```

---

## 6. 前端界面功能

### 6.1 主界面布局

| 区域 | 功能 |
|------|------|
| 顶部导航 | 系统标题和操作按钮 |
| 左侧面板 | 文件上传和参数设置 |
| 中间区域 | 视频/图像显示区 |
| 右侧面板 | 实时数据统计和AI建议 |
| 底部区域 | 专注度图表 |

### 6.2 操作说明

1. **上传文件**：点击"选择文件"按钮，选择图片或视频文件
2. **播放控制**：视频分析时可暂停/继续播放
3. **查看结果**：分析完成后显示专注度分数和行为统计
4. **AI交互**：在AI助手区域输入问题获取回答

---

## 7. AI服务配置

### 7.1 支持的AI服务

| 服务 | 类型 | 配置方式 |
|------|------|----------|
| Ollama | 本地部署 | 安装Ollama并运行 |
| OpenAI | API | 配置API Key |
| 通义千问 | API | 配置API Key |

### 7.2 Ollama配置（推荐）

```bash
# 1. 安装Ollama（参考官方文档）
# 2. 下载模型
ollama pull qwen2.5:7b

# 3. 启动Ollama服务
ollama serve
```

### 7.3 OpenAI配置

在系统设置中配置：
- Provider: OpenAI API
- API Key: 您的OpenAI API密钥
- Model: gpt-4o-mini（或其他模型）

---

## 8. 常见问题

### 8.1 模型加载失败

**问题**：启动时提示模型加载失败

**解决方案**：
```bash
# 检查模型文件是否存在
ls runs/detect/student_behaviour/weights/

# 如果不存在，先进行训练
python train_model.py
```

### 8.2 GPU内存不足

**问题**：训练时报错 "CUDA out of memory"

**解决方案**：
- 减小batch size（在train_model.py中设置）
- 使用更小的模型（如yolov8s.pt代替yolov8x.pt）
- 减小输入图像尺寸（imgsz=416）

### 8.3 检测人数少

**问题**：视频分析时检测到的人数太少

**解决方案**：
- 降低置信度阈值（conf参数，当前为0.10）
- 调整NMS阈值（iou参数，当前为0.35）
- 增加最大检测数（max_det参数，当前为200）

### 8.4 专注度不变

**问题**：专注度分数长时间保持不变

**解决方案**：
- 检查是否视频已停止（视频停止后专注度保持最后值）
- 上传新的视频文件进行分析

---

## 9. 项目结构总结

```
┌─────────────────────────────────────────────────────────────┐
│                    课堂学生行为监测系统                        │
├─────────────────────────────────────────────────────────────┤
│  数据集 (tupian/)                                          │
│    ├── train/       → 训练集图像和标签                        │
│    ├── valid/       → 验证集图像和标签                        │
│    ├── test/        → 测试集图像和标签                        │
│    └── data.yaml    → 数据集配置文件                          │
├─────────────────────────────────────────────────────────────┤
│  源文件                                                      │
│    ├── app.py       → Flask后端主应用                        │
│    ├── train_model.py → 模型训练脚本                        │
│    ├── test_model.py  → 模型测试脚本                        │
│    ├── ai_provider.py → AI服务抽象层                        │
│    └── templates/index.html → 前端界面                      │
├─────────────────────────────────────────────────────────────┤
│  模型文件 (runs/detect/student_behaviour/weights/)          │
│    ├── best.pt      → 最佳模型                              │
│    └── last.pt      → 最新检查点                            │
├─────────────────────────────────────────────────────────────┤
│  配置文件                                                    │
│    ├── requirements.txt → 环境依赖                          │
│    └── README.md       → 项目说明文档                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 10. 版本历史

| 版本 | 日期 | 说明 |
|------|------|------|
| 1.0.0 | 2026-05-18 | 初始版本发布 |

---

**项目团队**：刘梓玺（组长）、刘力通、陈若炫

**联系方式**：如有问题请联系项目负责人