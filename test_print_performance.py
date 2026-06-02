"""性能测试：分析 print() 在高频循环中的影响"""

import time
import numpy as np
import sys

# 模拟 left_pose 数据
left_pose = np.array([0.25, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0])

print("=" * 70)
print("性能测试：print() 在 50Hz 循环中的影响")
print("=" * 70)

# ============ 测试 1：有 print() ============
print("\n[测试1] 带 print(left_pose) 的 50Hz 循环（1000 次迭代）")
print("-" * 70)

start = time.perf_counter()
times_with_print = []

for i in range(1000):
    loop_start = time.perf_counter()
    
    # 模拟获取数据
    pose_data = np.array([0.25, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0])
    
    # ❌ 问题的代码：print() 在循环中
    print(left_pose)
    
    # 模拟一些计算（代表其他处理）
    _ = pose_data[:3]
    
    loop_end = time.perf_counter()
    loop_time = (loop_end - loop_start) * 1000  # 转换为毫秒
    times_with_print.append(loop_time)

print(f"平均循环时间: {np.mean(times_with_print):.2f} ms")
print(f"最大循环时间: {np.max(times_with_print):.2f} ms")
print(f"最小循环时间: {np.min(times_with_print):.2f} ms")
print(f"标准差: {np.std(times_with_print):.2f} ms")

# ============ 测试 2：无 print() ============
print("\n[测试2] 无 print() 的 50Hz 循环（1000 次迭代）")
print("-" * 70)

times_without_print = []

for i in range(1000):
    loop_start = time.perf_counter()
    
    # 模拟获取数据
    pose_data = np.array([0.25, 0.0, 0.15, 0.0, 0.0, 0.0, 1.0])
    
    # ✓ 移除 print()
    # print(left_pose)  # 注释掉
    
    # 模拟一些计算
    _ = pose_data[:3]
    
    loop_end = time.perf_counter()
    loop_time = (loop_end - loop_start) * 1000
    times_without_print.append(loop_time)

print(f"平均循环时间: {np.mean(times_without_print):.2f} ms")
print(f"最大循环时间: {np.max(times_without_print):.2f} ms")
print(f"最小循环时间: {np.min(times_without_print):.2f} ms")
print(f"标准差: {np.std(times_without_print):.2f} ms")

# ============ 对比分析 ============
print("\n" + "=" * 70)
print("【对比分析】")
print("=" * 70)

overhead_avg = np.mean(times_with_print) - np.mean(times_without_print)
overhead_max = np.max(times_with_print) - np.max(times_without_print)
overhead_percent = (overhead_avg / np.mean(times_without_print)) * 100 if np.mean(times_without_print) > 0 else 0

print(f"\n平均开销: {overhead_avg:.2f} ms ({overhead_percent:.1f}%)")
print(f"最大开销: {overhead_max:.2f} ms")
print(f"目标周期: {1000/50:.2f} ms (50Hz 预期周期)")

# ============ 关键指标 ============
print("\n" + "=" * 70)
print("【关键影响评估】")
print("=" * 70)

target_period_ms = 1000 / 50  # 20ms

with_print_miss = sum(1 for t in times_with_print if t > target_period_ms * 1.1) / len(times_with_print) * 100
without_print_miss = sum(1 for t in times_without_print if t > target_period_ms * 1.1) / len(times_without_print) * 100

print(f"\n1️⃣  【终端输出开销】")
print(f"   - 每次 print() 开销: ~{overhead_avg:.2f} ms")
print(f"   - 占周期的百分比: {(overhead_avg / target_period_ms) * 100:.1f}%")

print(f"\n2️⃣  【超期率（超过目标周期 10%）】")
print(f"   - 有 print(): {with_print_miss:.1f}% 的循环超期")
print(f"   - 无 print(): {without_print_miss:.1f}% 的循环超期")
print(f"   - 增加的超期数: {with_print_miss - without_print_miss:.1f}%")

print(f"\n3️⃣  【CPU 占用影响】")
print(f"   - print() 额外 CPU 占用: ~{overhead_percent:.1f}%")
print(f"   - 在 50Hz 循环中持续消耗")

print(f"\n4️⃣  【通信延迟影响】")
if overhead_avg > 2:
    print(f"   - ⚠️  平均延迟增加 {overhead_avg:.1f} ms")
    print(f"   - 对实时控制: 可能造成明显延迟")
else:
    print(f"   - ✓ 平均延迟增加 {overhead_avg:.2f} ms（可接受）")

print(f"\n5️⃣  【机械臂抖动风险】")
if np.std(times_with_print) > np.std(times_without_print) * 1.5:
    print(f"   - ⚠️  循环时间波动加剧")
    print(f"   - 标准差从 {np.std(times_without_print):.2f} ms → {np.std(times_with_print):.2f} ms")
    print(f"   - 可能导致机械臂抖动或控制不稳定")
else:
    print(f"   - ✓ 循环时间波动在可控范围")

print("\n" + "=" * 70)
print("【建议】")
print("=" * 70)
print("""
❌ 不要在 50Hz 高频循环中频繁调用 print()
   - 每 20ms 一次 print()（1000 次/秒的字符输出）
   - 导致终端 I/O 瓶颈

✅ 替代方案：
   1. 使用日志库的缓冲机制（如 logging）
   2. 只在关键时刻打印（每 5~10 次打印一次）
   3. 使用 logging.DEBUG 级别（可由日志配置控制）
   4. 使用条件打印：if i % 50 == 0: print(...)
   5. 将调试输出重定向到文件而非控制台

推荐做法：
   - 日常开发：关闭 DEBUG 打印
   - 调试时：使用降频打印（每 50 ms 打印一次）
   - 生产环境：完全关闭调试输出
""")
