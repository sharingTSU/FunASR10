#!/usr/bin/env python3
"""
虚拟麦克风流式热词评测框架
功能：
1. 模拟麦克风逐块发送音频到 FunASR 流式服务（WebSocket）
2. 在中途动态更新热词
3. 收集返回的识别片段，计算热词出现次数
4. 生成评估报告
"""

import asyncio
import json
import os
import time
import wave
import argparse
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
import statistics

import websockets
import numpy as np


@dataclass
class RecognitionResult:
    """识别结果数据类"""
    timestamp: float
    text: str
    is_final: bool
    mode: str
    confidence: Optional[float] = None
    hotword_matches: List[str] = field(default_factory=list)


@dataclass
class AudioChunk:
    """音频块数据类"""
    data: bytes
    timestamp: float
    chunk_index: int


class HotwordEvaluator:
    """热词评估器"""
    
    def __init__(self, hotwords: Dict[str, int]):
        """
        初始化热词评估器
        :param hotwords: 热词字典，格式为 {热词: 权重}
        """
        self.original_hotwords = hotwords.copy()
        self.updated_hotwords: Optional[Dict[str, int]] = None
        self.results_before_update: List[RecognitionResult] = []
        self.results_after_update: List[RecognitionResult] = []
        self.update_time: Optional[float] = None
        
    def set_updated_hotwords(self, hotwords: Dict[str, int], update_time: float):
        """
        设置更新后的热词
        :param hotwords: 更新后的热词字典
        :param update_time: 更新时间点
        """
        self.updated_hotwords = hotwords.copy()
        self.update_time = update_time
        
    def add_result(self, result: RecognitionResult):
        """
        添加识别结果
        :param result: 识别结果对象
        """
        current_hotwords = self.original_hotwords
        if self.updated_hotwords is not None and result.timestamp >= self.update_time:
            current_hotwords = self.updated_hotwords
            
        result.hotword_matches = [hw for hw in current_hotwords if hw in result.text]
        
        if self.update_time is None or result.timestamp < self.update_time:
            self.results_before_update.append(result)
        else:
            self.results_after_update.append(result)
            
    def calculate_metrics(self) -> Dict[str, Any]:
        """
        计算评估指标
        :return: 评估指标字典
        """
        metrics = {
            "original_hotwords": self.original_hotwords,
            "updated_hotwords": self.updated_hotwords,
            "update_time": self.update_time,
            "before_update": self._calculate_segment_metrics(self.results_before_update, self.original_hotwords),
            "after_update": self._calculate_segment_metrics(self.results_after_update, self.updated_hotwords or self.original_hotwords)
        }
        return metrics
        
    def _calculate_segment_metrics(self, results: List[RecognitionResult], hotwords: Dict[str, int]) -> Dict[str, Any]:
        """
        计算分段指标
        :param results: 识别结果列表
        :param hotwords: 热词字典
        :return: 分段指标字典
        """
        if not results:
            return {"count": 0, "hotword_matches": {}, "avg_confidence": 0.0}
            
        total_matches = {}
        confidences = []
        
        for result in results:
            for hw in result.hotword_matches:
                total_matches[hw] = total_matches.get(hw, 0) + 1
            if result.confidence is not None:
                confidences.append(result.confidence)
                
        return {
            "count": len(results),
            "hotword_matches": total_matches,
            "avg_confidence": statistics.mean(confidences) if confidences else 0.0
        }


class FunASRStreamingClient:
    """FunASR 流式客户端"""
    
    def __init__(self, 
                 ws_uri: str = "ws://localhost:10095",
                 mode: str = "2pass",
                 chunk_size: List[int] = [0, 10, 5],
                 hotwords: Optional[Dict[str, int]] = None):
        """
        初始化 FunASR 流式客户端
        :param ws_uri: WebSocket 服务地址
        :param mode: 识别模式 (offline, online, 2pass)
        :param chunk_size: 流式延迟配置
        :param hotwords: 初始热词字典
        """
        self.ws_uri = ws_uri
        self.mode = mode
        self.chunk_size = chunk_size
        self.initial_hotwords = hotwords or {}
        self.current_hotwords = hotwords or {}
        self.websocket = None
        self.results: List[RecognitionResult] = []
        self.start_time = time.time()
        
    async def connect(self):
        """建立 WebSocket 连接"""
        self.websocket = await websockets.connect(self.ws_uri)
        await self._send_initial_message()
        
    async def _send_initial_message(self):
        """发送初始消息"""
        message = {
            "mode": self.mode,
            "chunk_size": self.chunk_size,
            "encoder_chunk_look_back": 4,
            "decoder_chunk_look_back": 1,
            "chunk_interval": 10,
            "wav_name": "streaming_eval",
            "is_speaking": True,
            "wav_format": "pcm",
            "audio_fs": 16000
        }
        
        if self.current_hotwords:
            message["hotwords"] = json.dumps(self.current_hotwords, ensure_ascii=False)
            
        await self.websocket.send(json.dumps(message))
        
    async def send_audio_chunk(self, chunk: bytes):
        """发送音频块"""
        if self.websocket:
            await self.websocket.send(chunk)
            
    async def update_hotwords(self, hotwords: Dict[str, int]):
        """
        更新热词
        注意：FunASR 目前不支持动态热词更新，需要断开重连
        :param hotwords: 新的热词字典
        """
        self.current_hotwords = hotwords
        
        if self.websocket:
            await self.websocket.close()
            
        await self.connect()
        
    async def receive_results(self) -> List[RecognitionResult]:
        """接收识别结果"""
        results = []
        try:
            while True:
                try:
                    message = await asyncio.wait_for(self.websocket.recv(), timeout=0.1)
                    result = self._parse_result(message)
                    if result:
                        results.append(result)
                        self.results.append(result)
                except asyncio.TimeoutError:
                    break
        except websockets.exceptions.ConnectionClosed:
            pass
        return results
        
    def _parse_result(self, message: str) -> Optional[RecognitionResult]:
        """
        解析识别结果
        :param message: WebSocket 消息
        :return: 识别结果对象
        """
        try:
            data = json.loads(message)
            timestamp = time.time() - self.start_time
            
            result = RecognitionResult(
                timestamp=timestamp,
                text=data.get("text", ""),
                is_final=data.get("is_final", False),
                mode=data.get("mode", ""),
                confidence=data.get("confidence")
            )
            return result
        except json.JSONDecodeError:
            return None
            
    async def close(self):
        """关闭连接"""
        if self.websocket:
            end_message = {"is_speaking": False}
            await self.websocket.send(json.dumps(end_message))
            
            await asyncio.sleep(0.5)
            await self.receive_results()
            
            await self.websocket.close()


class AudioStreamer:
    """音频流处理器"""
    
    def __init__(self, sample_rate: int = 16000, channels: int = 1, sample_width: int = 2):
        """
        初始化音频流处理器
        :param sample_rate: 采样率
        :param channels: 声道数
        :param sample_width: 采样宽度（字节）
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.sample_width = sample_width
        
    def read_wav_file(self, file_path: str) -> np.ndarray:
        """
        读取 WAV 文件
        :param file_path: WAV 文件路径
        :return: 音频数据数组
        """
        with wave.open(file_path, 'rb') as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            
            raw_data = wf.readframes(n_frames)
            
        audio_data = np.frombuffer(raw_data, dtype=np.int16)
        
        if n_channels > 1:
            audio_data = audio_data[::n_channels]
            
        if sample_rate != self.sample_rate:
            from scipy import signal
            number_of_samples = round(len(audio_data) * float(self.sample_rate) / sample_rate)
            audio_data = signal.resample(audio_data, number_of_samples)
            audio_data = audio_data.astype(np.int16)
            
        return audio_data
        
    def split_audio_into_chunks(self, audio_data: np.ndarray, chunk_duration_seconds: float) -> List[AudioChunk]:
        """
        将音频数据分割成块
        :param audio_data: 音频数据数组
        :param chunk_duration_seconds: 每个块的持续时间（秒）
        :return: 音频块列表
        """
        samples_per_chunk = int(self.sample_rate * chunk_duration_seconds)
        chunks = []
        
        for i in range(0, len(audio_data), samples_per_chunk):
            chunk_data = audio_data[i:i + samples_per_chunk]
            
            if len(chunk_data) < samples_per_chunk:
                padding = np.zeros(samples_per_chunk - len(chunk_data), dtype=np.int16)
                chunk_data = np.concatenate([chunk_data, padding])
                
            chunk = AudioChunk(
                data=chunk_data.tobytes(),
                timestamp=i / self.sample_rate,
                chunk_index=i // samples_per_chunk
            )
            chunks.append(chunk)
            
        return chunks


class ReportGenerator:
    """报告生成器"""
    
    @staticmethod
    def generate_html_report(metrics: Dict[str, Any], 
                            test_audio_files: List[str],
                            hotwords: Dict[str, int],
                            output_path: str = "eval_report.html"):
        """
        生成 HTML 评估报告
        :param metrics: 评估指标
        :param test_audio_files: 测试音频文件列表
        :param hotwords: 热词字典
        :param output_path: 输出文件路径
        """
        html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>虚拟麦克风流式热词评测报告</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {{
            font-family: 'Microsoft YaHei', Arial, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        h1, h2, h3 {{
            color: #2c3e50;
            border-bottom: 2px solid #3498db;
            padding-bottom: 10px;
        }}
        .container {{
            background-color: white;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .metrics-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }}
        .metric-card {{
            background-color: #f8f9fa;
            border-radius: 8px;
            padding: 15px;
            border-left: 4px solid #3498db;
        }}
        .metric-card h3 {{
            margin-top: 0;
            color: #3498db;
            border-bottom: none;
            padding-bottom: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: left;
        }}
        th {{
            background-color: #f2f2f2;
            font-weight: bold;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        .chart-container {{
            position: relative;
            height: 400px;
            margin-top: 20px;
        }}
        .highlight {{
            background-color: #fff3cd;
            padding: 10px;
            border-radius: 4px;
            border-left: 4px solid #ffc107;
        }}
        .success {{
            background-color: #d4edda;
            padding: 10px;
            border-radius: 4px;
            border-left: 4px solid #28a745;
        }}
        .info {{
            background-color: #d1ecf1;
            padding: 10px;
            border-radius: 4px;
            border-left: 4px solid #17a2b8;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>虚拟麦克风流式热词评测报告</h1>
        
        <div class="info">
            <strong>评测时间：</strong>{time.strftime('%Y-%m-%d %H:%M:%S')}<br>
            <strong>测试音频数量：</strong>{len(test_audio_files)} 条<br>
            <strong>热词数量：</strong>{len(hotwords)} 个
        </div>
    </div>
    
    <div class="container">
        <h2>1. 测试配置</h2>
        
        <h3>1.1 热词配置</h3>
        <table>
            <thead>
                <tr>
                    <th>热词</th>
                    <th>权重</th>
                </tr>
            </thead>
            <tbody>
                {''.join([f'<tr><td>{hw}</td><td>{weight}</td></tr>' for hw, weight in hotwords.items()])}
            </tbody>
        </table>
        
        <h3>1.2 测试音频文件</h3>
        <table>
            <thead>
                <tr>
                    <th>序号</th>
                    <th>文件名</th>
                </tr>
            </thead>
            <tbody>
                {''.join([f'<tr><td>{i+1}</td><td>{os.path.basename(f)}</td></tr>' for i, f in enumerate(test_audio_files)])}
            </tbody>
        </table>
    </div>
    
    <div class="container">
        <h2>2. 评估结果</h2>
        
        <div class="metrics-grid">
            <div class="metric-card">
                <h3>2.1 热词更新前指标</h3>
                <p><strong>识别结果数量：</strong>{metrics['before_update']['count']}</p>
                <p><strong>平均置信度：</strong>{metrics['before_update']['avg_confidence']:.4f}</p>
                <h4>热词匹配情况：</h4>
                <table>
                    <thead>
                        <tr>
                            <th>热词</th>
                            <th>匹配次数</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join([f'<tr><td>{hw}</td><td>{count}</td></tr>' for hw, count in metrics['before_update']['hotword_matches'].items()])}
                    </tbody>
                </table>
            </div>
            
            <div class="metric-card">
                <h3>2.2 热词更新后指标</h3>
                <p><strong>识别结果数量：</strong>{metrics['after_update']['count']}</p>
                <p><strong>平均置信度：</strong>{metrics['after_update']['avg_confidence']:.4f}</p>
                <h4>热词匹配情况：</h4>
                <table>
                    <thead>
                        <tr>
                            <th>热词</th>
                            <th>匹配次数</th>
                        </tr>
                    </thead>
                    <tbody>
                        {''.join([f'<tr><td>{hw}</td><td>{count}</td></tr>' for hw, count in metrics['after_update']['hotword_matches'].items()])}
                    </tbody>
                </table>
            </div>
        </div>
    </div>
    
    <div class="container">
        <h2>3. 可视化分析</h2>
        
        <div class="chart-container">
            <canvas id="confidenceChart"></canvas>
        </div>
        
        <div class="chart-container">
            <canvas id="hotwordChart"></canvas>
        </div>
    </div>
    
    <div class="container">
        <h2>4. 结论</h2>
        
        <div class="highlight">
            <strong>热词更新时间点：</strong>第 {metrics['update_time']:.1f} 秒<br>
            <strong>更新前热词：</strong>{', '.join(metrics['original_hotwords'].keys())}<br>
            <strong>更新后热词：</strong>{', '.join((metrics['updated_hotwords'] or metrics['original_hotwords']).keys())}
        </div>
        
        <div class="success" style="margin-top: 15px;">
            <strong>评测完成！</strong> 详细数据请参考上方表格和图表。
        </div>
    </div>
    
    <script>
        // 置信度对比图表
        const ctx1 = document.getElementById('confidenceChart').getContext('2d');
        new Chart(ctx1, {{
            type: 'bar',
            data: {{
                labels: ['更新前', '更新后'],
                datasets: [{{
                    label: '平均置信度',
                    data: [{metrics['before_update']['avg_confidence']:.4f}, {metrics['after_update']['avg_confidence']:.4f}],
                    backgroundColor: [
                        'rgba(54, 162, 235, 0.7)',
                        'rgba(75, 192, 192, 0.7)'
                    ],
                    borderColor: [
                        'rgba(54, 162, 235, 1)',
                        'rgba(75, 192, 192, 1)'
                    ],
                    borderWidth: 1
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    title: {{
                        display: true,
                        text: '热词更新前后置信度对比',
                        font: {{ size: 16 }}
                    }},
                    legend: {{
                        display: false
                    }}
                }},
                scales: {{
                    y: {{
                        beginAtZero: true,
                        max: 1.0
                    }}
                }}
            }}
        }});
        
        // 热词匹配次数图表
        const ctx2 = document.getElementById('hotwordChart').getContext('2d');
        const hotwords = {list(hotwords.keys())};
        const beforeCounts = {[metrics['before_update']['hotword_matches'].get(hw, 0) for hw in hotwords]};
        const afterCounts = {[metrics['after_update']['hotword_matches'].get(hw, 0) for hw in hotwords]};
        
        new Chart(ctx2, {{
            type: 'bar',
            data: {{
                labels: hotwords,
                datasets: [
                    {{
                        label: '更新前',
                        data: beforeCounts,
                        backgroundColor: 'rgba(54, 162, 235, 0.7)',
                        borderColor: 'rgba(54, 162, 235, 1)',
                        borderWidth: 1
                    }},
                    {{
                        label: '更新后',
                        data: afterCounts,
                        backgroundColor: 'rgba(75, 192, 192, 0.7)',
                        borderColor: 'rgba(75, 192, 192, 1)',
                        borderWidth: 1
                    }}
                ]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    title: {{
                        display: true,
                        text: '热词更新前后匹配次数对比',
                        font: {{ size: 16 }}
                    }}
                }},
                scales: {{
                    y: {{
                        beginAtZero: true
                    }}
                }}
            }}
        }});
    </script>
</body>
</html>
"""
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
            
        print(f"报告已生成: {output_path}")


async def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='虚拟麦克风流式热词评测框架')
    parser.add_argument('--audio_dir', type=str, default='test_audio',
                       help='测试音频目录')
    parser.add_argument('--hotwords_file', type=str, default='hotwords.json',
                       help='热词组 JSON 文件')
    parser.add_argument('--ws_uri', type=str, default='ws://localhost:10095',
                       help='FunASR WebSocket 服务地址')
    parser.add_argument('--chunk_duration', type=float, default=0.5,
                       help='每个音频块的持续时间（秒）')
    parser.add_argument('--update_time', type=float, default=3.0,
                       help='热词更新时间点（秒）')
    parser.add_argument('--output_report', type=str, default='eval_report.html',
                       help='输出报告路径')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.audio_dir):
        print(f"错误: 音频目录不存在: {args.audio_dir}")
        return
    
    if not os.path.exists(args.hotwords_file):
        print(f"错误: 热词文件不存在: {args.hotwords_file}")
        return
    
    with open(args.hotwords_file, 'r', encoding='utf-8') as f:
        hotwords_config = json.load(f)
        
    original_hotwords = hotwords_config.get('original', {})
    updated_hotwords = hotwords_config.get('updated', original_hotwords)
    
    audio_files = [os.path.join(args.audio_dir, f) for f in os.listdir(args.audio_dir)
                  if f.endswith(('.wav', '.pcm'))]
    audio_files.sort()
    
    if not audio_files:
        print(f"错误: 音频目录中没有找到音频文件")
        return
    
    print(f"找到 {len(audio_files)} 个音频文件")
    print(f"初始热词: {original_hotwords}")
    print(f"更新热词: {updated_hotwords}")
    
    evaluator = HotwordEvaluator(original_hotwords)
    audio_streamer = AudioStreamer()
    
    all_results = []
    all_audio_chunks = []
    
    for audio_file in audio_files:
        print(f"处理音频文件: {audio_file}")
        
        try:
            audio_data = audio_streamer.read_wav_file(audio_file)
            chunks = audio_streamer.split_audio_into_chunks(audio_data, args.chunk_duration)
            
            for chunk in chunks:
                chunk.timestamp += len(all_audio_chunks) * args.chunk_duration
                
            all_audio_chunks.extend(chunks)
            
        except Exception as e:
            print(f"处理音频文件 {audio_file} 时出错: {e}")
            continue
    
    if not all_audio_chunks:
        print("错误: 没有有效的音频块")
        return
    
    print(f"总共生成 {len(all_audio_chunks)} 个音频块")
    
    client = FunASRStreamingClient(
        ws_uri=args.ws_uri,
        hotwords=original_hotwords
    )
    
    try:
        print(f"连接到 FunASR 服务: {args.ws_uri}")
        await client.connect()
        
        update_chunk_index = int(args.update_time / args.chunk_duration)
        hotwords_updated = False
        
        for i, chunk in enumerate(all_audio_chunks):
            if not hotwords_updated and i >= update_chunk_index:
                print(f"在第 {args.update_time:.1f} 秒更新热词")
                evaluator.set_updated_hotwords(updated_hotwords, args.update_time)
                await client.update_hotwords(updated_hotwords)
                hotwords_updated = True
            
            await client.send_audio_chunk(chunk.data)
            
            results = await client.receive_results()
            for result in results:
                evaluator.add_result(result)
                all_results.append(result)
                print(f"[{result.timestamp:.2f}s] {result.text} (final={result.is_final})")
            
            await asyncio.sleep(args.chunk_duration * 0.1)
        
        print("发送结束信号...")
        await client.close()
        
        final_results = await client.receive_results()
        for result in final_results:
            evaluator.add_result(result)
            all_results.append(result)
            print(f"[{result.timestamp:.2f}s] {result.text} (final={result.is_final})")
            
    except Exception as e:
        print(f"执行过程中出错: {e}")
        import traceback
        traceback.print_exc()
    
    metrics = evaluator.calculate_metrics()
    print("\n评估指标:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    
    ReportGenerator.generate_html_report(
        metrics=metrics,
        test_audio_files=audio_files,
        hotwords=original_hotwords,
        output_path=args.output_report
    )
    
    print(f"\n评测完成！")
    print(f"总识别结果数: {len(all_results)}")


if __name__ == "__main__":
    asyncio.run(main())
