import os
import cv2
import re
import numpy as np
import pandas as pd
from tqdm import tqdm

def calculate_optical_flow(frame1, frame2):
    """
    计算两帧之间的稠密光流，返回 [u, v, os] 组成的 3 通道图像。
    """
    gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
    
    # Farneback 光流计算
    flow = cv2.calcOpticalFlowFarneback(gray1, gray2, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    
    u = flow[..., 0]
    v = flow[..., 1]
    
    # 计算光流应变 (Optical Strain)
    du_dx, du_dy = np.gradient(u)
    dv_dx, dv_dy = np.gradient(v)
    os_feature = np.sqrt(du_dx**2 + dv_dy**2 + 0.5 * (du_dy + dv_dx)**2)
    
    # 将 u, v, os 分别归一化到 0-255，方便保存为图片
    u_norm = cv2.normalize(u, None, 0, 255, cv2.NORM_MINMAX)
    v_norm = cv2.normalize(v, None, 0, 255, cv2.NORM_MINMAX)
    os_norm = cv2.normalize(os_feature, None, 0, 255, cv2.NORM_MINMAX)
    
    # 组合成 3 通道 (H, W, 3)
    flow_img = np.stack([u_norm, v_norm, os_norm], axis=-1).astype(np.uint8)
    return flow_img

def get_frame_path(subject_dir, frame_num):
    """
    万能图片查找函数：不猜后缀名，只要数字对得上就抓取！
    """
    # 如果连表情文件夹（比如 EP18_49）都不存在，直接返回 None
    if not os.path.exists(subject_dir):
        print(f"      -> [警告] 找不到文件夹: {subject_dir}")
        return None
        
    target_num = int(frame_num)
    
    # 遍历文件夹里的所有真实文件
    for filename in os.listdir(subject_dir):
        # 用正则提取文件名里的所有数字 (比如 "img16.jpg" 会提取出 ['16'])
        numbers = re.findall(r'\d+', filename)
        if numbers:
            # 只要文件名最后面的数字和我们要找的帧号一样，就是它了！
            if int(numbers[-1]) == target_num:
                return os.path.join(subject_dir, filename)
                
    print(f"      -> [警告] 文件夹里没有找到包含数字 {target_num} 的图片！")
    return None

def main():
    # ================= 路径配置区 =================
    dataset_root = r"D:/Code/ME_dateset/casme"
    
    # 1. 标签文件路径 (请确认你的 Excel 文件具体叫什么名字，一般在数据集根目录)
    excel_path = excel_path = r"D:/Code/ME_dateset/casme/CASME2-coding-20140508.xlsx" 
    
    # 2. 原始图片文件夹 (CASME II 的裁剪后图片通常放在 Cropped 文件夹下)
    img_root = os.path.join(dataset_root, "CASME2_CROPPED_IMAGES")
    
    # 3. 三阶段光流图的保存目录
    save_root = os.path.join(dataset_root, "multiphase_flow")
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    # ===============================================

    print("正在读取 CASME II 标签文件...")
    try:
        # CASME2 的 excel 表头通常包含 Subject, Filename, OnsetFrame, ApexFrame, OffsetFrame
        df = pd.read_excel(excel_path)
    except Exception as e:
        print(f"读取 Excel 失败，请检查文件路径或安装 openpyxl: {e}")
        return

    # 清理可能存在的空行
    df = df.dropna(subset=['Subject', 'Filename', 'OnsetFrame', 'ApexFrame', 'OffsetFrame'])

    print(f"共发现 {len(df)} 个微表情样本，开始提取三阶段光流...")
    
    success_count = 0
    fail_count = 0

    # 遍历每一个微表情样本
    for index, row in tqdm(df.iterrows(), total=len(df)):
        try:
            # 解析 Excel 数据
            subject = str(row['Subject']).zfill(2) # e.g., '01'
            ep_name = str(row['Filename'])         # e.g., 'EP12_01f'
            onset = int(row['OnsetFrame'])
            apex = int(row['ApexFrame'])
            offset = int(row['OffsetFrame'])
            
            # 计算中间帧
            mid = onset + (apex - onset) // 2
            
            # 拼接该样本的图片所在目录
            sample_dir = os.path.join(img_root, f"sub{subject}", ep_name)
            if not os.path.exists(sample_dir):
                # 有些文件夹命名可能是直接写 subject 名字，兼容处理
                sample_dir = os.path.join(img_root, subject, ep_name)
            
            # 获取四张关键帧的绝对路径
            onset_path = get_frame_path(sample_dir, onset)
            mid_path = get_frame_path(sample_dir, mid)
            apex_path = get_frame_path(sample_dir, apex)
            offset_path = get_frame_path(sample_dir, offset)
            
            # 【把你加在这里】打印出来看看路径到底差在哪里
            print(f"\n[DEBUG] 正在寻找的文件夹路径是: {sample_dir}")
            print(f"[DEBUG] 我试图寻找的 Onset 图片名叫: img{str(onset).zfill(3)}.jpg 或类似名字")
            

            if not all([onset_path, mid_path, apex_path, offset_path]):
                print(f"\n[跳过] 找不到样本 sub{subject}_{ep_name} 的全部关键帧图片。")
                fail_count += 1
                continue
            
            # 读取图片
            frame_onset = cv2.imread(onset_path)
            frame_mid = cv2.imread(mid_path)
            frame_apex = cv2.imread(apex_path)
            frame_offset = cv2.imread(offset_path)
            
            # 计算三阶段光流
            flow1 = calculate_optical_flow(frame_onset, frame_mid)
            flow2 = calculate_optical_flow(frame_mid, frame_apex)
            flow3 = calculate_optical_flow(frame_apex, frame_offset)
            
            # 统一命名格式，方便你的 main_HTNet.py 后续读取
            # 命名风格示例: sub01_EP12_01f_flow1.png
            base_filename = f"sub{subject}_{ep_name}"
            
            cv2.imwrite(os.path.join(save_root, f"{base_filename}_flow1.png"), flow1)
            cv2.imwrite(os.path.join(save_root, f"{base_filename}_flow2.png"), flow2)
            cv2.imwrite(os.path.join(save_root, f"{base_filename}_flow3.png"), flow3)
            
            success_count += 1
            
        except Exception as e:
            print(f"\n[错误] 处理样本 sub{subject}_{ep_name} 时发生异常: {e}")
            fail_count += 1

    print("\n================ 处理完成 ================")
    print(f"成功提取: {success_count} 个样本")
    print(f"失败/跳过: {fail_count} 个样本")
    print(f"文件已保存至: {save_root}")

if __name__ == "__main__":
    main()