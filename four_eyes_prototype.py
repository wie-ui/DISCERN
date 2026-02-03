# -*- coding: utf-8 -*-
"""
《DISCERN》最终完整版 - "四双眼"
结合了：修复的物理引擎 + 完整的艺术UI + 视角切换功能
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.animation import FuncAnimation
import matplotlib.font_manager as fm
from collections import deque

# ========== 1. 字体与样式配置 ==========
font_names = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC", "PingFang SC", "Microsoft YaHei"]
available_fonts = [f.name for f in fm.fontManager.ttflist]
for font in font_names:
    if font in available_fonts:
        plt.rcParams["font.family"] = font
        break
plt.rcParams["axes.unicode_minus"] = False

# ===================== 2. 核心物理系统 (已修复Bug) =====================
class WildfireSystem:
    def __init__(self):
        # 特征值: 实部 0.3 (保证发散), 虚部 1.0 (保证旋转)
        self.A = np.array([[0.3, 1], [-1, 0.3]], dtype=np.float64)
        self.state = np.array([1.0, 0.0], dtype=np.float64) 
        self.dt = 0.03
        self.is_running = True
        self.history_deque = deque(maxlen=800) # 记录最近800帧
        self.history_deque.append(self.state.copy())

    def update(self, k_gain):
        if not self.is_running:
            return self.state
        
        # 控制逻辑: u = -Kx
        # 使用 tanh 让控制力平滑，但 k=0 时必须绝对为 0
        effective_k = np.tanh(k_gain) * 2.0 
        control_input = -effective_k * self.state
        
        # 欧拉积分
        state_dot = self.A @ self.state + control_input
        self.state = self.state + self.dt * state_dot
        
        self.history_deque.append(self.state.copy())
        return self.state

    def get_history(self):
        return np.array(list(self.history_deque))

    def reset(self):
        self.state = np.array([1.0, 0.0], dtype=np.float64)
        self.history_deque.clear()
        self.history_deque.append(self.state.copy())
        self.is_running = True

fire = WildfireSystem()

# ===================== 3. 界面布局与初始化 =====================
fig, axs = plt.subplots(2, 2, figsize=(12, 10))
plt.subplots_adjust(left=0.08, right=0.92, top=0.9, bottom=0.2, hspace=0.35, wspace=0.3)

# 存储所有绘图元素用于更新
artists = {}

# --- A. 逻辑织工 (相平面) ---
ax1 = axs[0, 0]
ax1.set_title('【逻辑织工】相平面 - 因果流', fontsize=12, fontweight='bold', color='#2E86C1')
ax1.set_xlabel('状态 x1'); ax1.set_ylabel('状态 x2')
ax1.grid(True, alpha=0.3)
ax1.axhline(0, color='k', alpha=0.1); ax1.axvline(0, color='k', alpha=0.1)

# 静态向量场 (背景)
x_range = np.linspace(-3, 3, 15)
X, Y = np.meshgrid(x_range, x_range)
U = fire.A[0,0]*X + fire.A[0,1]*Y
V = fire.A[1,0]*X + fire.A[1,1]*Y
ax1.quiver(X, Y, U, V, alpha=0.2, color='gray')

weaver_scat, = ax1.plot([], [], 'ro', markersize=8, zorder=5)
weaver_traj, = ax1.plot([], [], 'r-', alpha=0.6, linewidth=1.5)
artists['weaver'] = (weaver_scat, weaver_traj)

# --- B. 谐波歌者 (时域) ---
ax2 = axs[0, 1]
ax2.set_title('【谐波歌者】频率视图 - 韵律', fontsize=12, fontweight='bold', color='#8E44AD')
ax2.set_xlabel('时间'); ax2.set_ylabel('振幅')
ax2.grid(True, alpha=0.3)

singer_line1, = ax2.plot([], [], 'b-', label='x1 (实部)', linewidth=2)
singer_line2, = ax2.plot([], [], 'g-', label='x2 (虚部)', linewidth=2, alpha=0.7)
ax2.legend(loc='upper right', fontsize=8)
artists['singer'] = (singer_line1, singer_line2)

# --- C. 生命医师 (能量) ---
ax3 = axs[1, 0]
ax3.set_title('【生命医师】能量视图 - 健康度', fontsize=12, fontweight='bold', color='#27AE60')
ax3.set_xlabel('时间'); ax3.set_ylabel('系统能量')
ax3.grid(True, alpha=0.3)

# 能量区域背景
ax3.axhspan(0, 1, color='green', alpha=0.1) # 安全
ax3.axhspan(1, 5, color='yellow', alpha=0.1) # 警告
ax3.axhspan(5, 1000, color='red', alpha=0.05) # 危险

doctor_line, = ax3.plot([], [], 'k-', linewidth=2)
artists['doctor'] = (doctor_line,)

# --- D. 机械师 (控制台) ---
ax4 = axs[1, 1]
ax4.set_title('【机械师】控制面板 - 参数监控', fontsize=12, fontweight='bold', color='#E74C3C')
ax4.grid(True, axis='y', alpha=0.3)
ax4.set_xticks([0, 1, 2, 3])
ax4.set_xticklabels(['x1', 'x2', 'Eig(Re)', 'Eig(Im)'])
ax4.set_ylim(-5, 5)

# 柱状图
bars = ax4.bar([0, 1, 2, 3], [0, 0, 0, 0], color=['#3498DB', '#2ECC71', '#F39C12', '#9B59B6'])
mechanic_text = ax4.text(1.5, 4.0, '', ha='center', fontsize=10, fontweight='bold')
artists['mechanic'] = (bars, mechanic_text)

# 保存原始位置用于恢复
original_positions = {
    'weaver': ax1.get_position(),
    'singer': ax2.get_position(),
    'doctor': ax3.get_position(),
    'mechanic': ax4.get_position()
}

# ===================== 4. 控件与交互 =====================
# 滑块
ax_slider = plt.axes([0.15, 0.05, 0.5, 0.03])
slider = Slider(ax_slider, '控制强度', 0.0, 2.0, valinit=0.0, color='#E74C3C')

# 按钮群
ax_reset = plt.axes([0.82, 0.05, 0.08, 0.04])
btn_reset = Button(ax_reset, '重置', color='#D7BDE2')

ax_pause = plt.axes([0.72, 0.05, 0.08, 0.04])
btn_pause = Button(ax_pause, '暂停', color='#F9E79F')

# 视角切换按钮
ax_btn_w = plt.axes([0.15, 0.1, 0.1, 0.04])
btn_w = Button(ax_btn_w, '织工', color='#D6EAF8')

ax_btn_s = plt.axes([0.27, 0.1, 0.1, 0.04])
btn_s = Button(ax_btn_s, '歌者', color='#E8DAEF')

ax_btn_d = plt.axes([0.39, 0.1, 0.1, 0.04])
btn_d = Button(ax_btn_d, '医师', color='#D5F4E6')

ax_btn_m = plt.axes([0.51, 0.1, 0.1, 0.04])
btn_m = Button(ax_btn_m, '机械师', color='#FADBD8')

ax_btn_restore = plt.axes([0.72, 0.1, 0.18, 0.04])
btn_restore = Button(ax_btn_restore, '恢复四视图', color='#ECF0F1')

# ===================== 5. 动画循环 (核心逻辑) =====================
def update(frame):
    # 1. 显式读取滑块值 (解决 Ghost Hand Bug)
    k_gain = slider.val
    
    # 2. 更新物理
    fire.update(k_gain)
    
    # 3. 获取数据
    hist = fire.get_history()
    t_arr = np.arange(len(hist)) * fire.dt
    x1, x2 = fire.state
    
    # --- 计算动态范围 (Auto-Scaling) ---
    # 确保视图随数据扩大
    max_val = np.max(np.abs(hist)) if len(hist) > 0 else 1.0
    view_limit = max(3.0, max_val * 1.2)
    
    # A. 织工更新
    artists['weaver'][0].set_data([x1], [x2])
    artists['weaver'][1].set_data(hist[:, 0], hist[:, 1])
    ax1.set_xlim(-view_limit, view_limit)
    ax1.set_ylim(-view_limit, view_limit)
    
    # B. 歌者更新
    artists['singer'][0].set_data(t_arr, hist[:, 0])
    artists['singer'][1].set_data(t_arr, hist[:, 1])
    if len(t_arr) > 0:
        ax2.set_xlim(max(0, t_arr[-1] - 10), t_arr[-1] + 0.5)
        ax2.set_ylim(-view_limit, view_limit)
        
    # C. 医师更新
    energy = hist[:, 0]**2 + hist[:, 1]**2
    artists['doctor'][0].set_data(t_arr, energy)
    if len(t_arr) > 0:
        ax3.set_xlim(max(0, t_arr[-1] - 10), t_arr[-1] + 0.5)
        max_e = np.max(energy)
        ax3.set_ylim(0, max(5.0, max_e * 1.2))
        
    # D. 机械师更新 (条形图)
    eff_k = np.tanh(k_gain) * 2.0
    eig_real = 0.3 - eff_k # 简化的特征值估算
    
    bars = artists['mechanic'][0]
    bars[0].set_height(x1)
    bars[1].set_height(x2)
    bars[2].set_height(eig_real)
    bars[3].set_height(1.0) # 虚部恒定
    
    # 动态Y轴
    ax4.set_ylim(-view_limit, view_limit)
    
    # 状态文本
    txt = artists['mechanic'][1]
    if eig_real > 0:
        txt.set_text("警告: 发散中")
        txt.set_color('red')
    else:
        txt.set_text("状态: 收敛中")
        txt.set_color('green')
    # 保持文本在视野上方
    txt.set_position((1.5, view_limit * 0.8))
    
    return []

# ===================== 6. 按钮功能实现 =====================

def reset_game(event):
    fire.reset()
    slider.set_val(0.0) # 归零滑块
    # 清除旧线条
    artists['weaver'][1].set_data([], [])
    artists['singer'][0].set_data([], [])
    artists['singer'][1].set_data([], [])
    artists['doctor'][0].set_data([], [])
    
def toggle_pause(event):
    fire.is_running = not fire.is_running

def set_focus(target_ax_name):
    """切换视图的核心逻辑"""
    # 隐藏所有
    ax1.set_visible(False)
    ax2.set_visible(False)
    ax3.set_visible(False)
    ax4.set_visible(False)
    
    # 显示目标
    target_ax = None
    if target_ax_name == 'weaver': target_ax = ax1
    elif target_ax_name == 'singer': target_ax = ax2
    elif target_ax_name == 'doctor': target_ax = ax3
    elif target_ax_name == 'mechanic': target_ax = ax4
    
    if target_ax:
        target_ax.set_visible(True)
        # 放大占满主要区域
        target_ax.set_position([0.08, 0.2, 0.9, 0.7])
        fig.suptitle(f"当前专注模式: {target_ax.get_title()}", fontsize=14, color='gray')
    
    fig.canvas.draw_idle()

def restore_all(event):
    """恢复四视图"""
    ax1.set_visible(True); ax1.set_position(original_positions['weaver'])
    ax2.set_visible(True); ax2.set_position(original_positions['singer'])
    ax3.set_visible(True); ax3.set_position(original_positions['doctor'])
    ax4.set_visible(True); ax4.set_position(original_positions['mechanic'])
    fig.suptitle('《DISCERN》: 四双眼看同一场火', fontsize=16, fontweight='bold')
    fig.canvas.draw_idle()

# 绑定事件
btn_reset.on_clicked(reset_game)
btn_pause.on_clicked(toggle_pause)
btn_w.on_clicked(lambda x: set_focus('weaver'))
btn_s.on_clicked(lambda x: set_focus('singer'))
btn_d.on_clicked(lambda x: set_focus('doctor'))
btn_m.on_clicked(lambda x: set_focus('mechanic'))
btn_restore.on_clicked(restore_all)
slider.on_changed(lambda x: None) # 占位，实际逻辑在 update loop

# ===================== 7. 启动 =====================
fig.suptitle('《DISCERN》: 四双眼看同一场火', fontsize=16, fontweight='bold')

ani = FuncAnimation(fig, update, interval=30, blit=False, cache_frame_data=False)
plt.show()
