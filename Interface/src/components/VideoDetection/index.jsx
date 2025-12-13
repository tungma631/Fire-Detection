import { useState, useRef, useEffect } from 'react';
import { Video, Upload, Download, Clock, Play, Pause, Flame, Wind, Activity } from 'lucide-react';
import { api } from '../../services/api';
import { DetectionBadge, AlertBanner, LoadingSpinner, ErrorMessage, StatCard } from '../common';

export const VideoDetection = () => {
  const [mode, setMode] = useState('path'); // 'path' or 'upload'
  const [path, setPath] = useState('');
  const [file, setFile] = useState(null);
  const [confidence, setConfidence] = useState(0.5);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  
  // Real-time streaming state
  const [streaming, setStreaming] = useState(false);
  const [frameData, setFrameData] = useState(null);
  const [stats, setStats] = useState({
    frameIndex: 0,
    totalFrames: 0,
    fireCount: 0,
    smokeCount: 0
  });
  
  const wsRef = useRef(null);
  const canvasRef = useRef(null);

  useEffect(() => {
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  const startStreaming = async () => {
    if (!path.trim()) {
      setError('Please enter a video path or URL');
      return;
    }

    setLoading(true);
    setError(null);
    setFrameData(null);
    setStats({ frameIndex: 0, totalFrames: 0, fireCount: 0, smokeCount: 0 });

    try {
      const ws = new WebSocket('ws://localhost:8000/ws/video');
      wsRef.current = ws;

      ws.onopen = () => {
        console.log('WebSocket connected');
        ws.send(JSON.stringify({
          path: path,
          confidence: confidence
        }));
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        
        if (data.error) {
          setError(data.error);
          setLoading(false);
          setStreaming(false);
          ws.close();
          return;
        }

        if (data.status === 'downloading') {
          setLoading(true);
          console.log(data.message);
          return;
        }

        if (data.status === 'started') {
          setLoading(false);
          setStreaming(true);
          setStats(prev => ({ ...prev, totalFrames: data.total_frames }));
          return;
        }

        if (data.status === 'completed') {
          setStreaming(false);
          setStats(prev => ({
            ...prev,
            frameIndex: data.total_frames,
            fireCount: data.frames_with_fire,
            smokeCount: data.frames_with_smoke
          }));
          ws.close();
          return;
        }

        if (data.frame) {
          setFrameData(data.frame);
          setStats({
            frameIndex: data.frame_index,
            totalFrames: data.total_frames,
            fireCount: data.fire_count,
            smokeCount: data.smoke_count
          });
          
          // Draw frame on canvas
          if (canvasRef.current) {
            const img = new Image();
            img.onload = () => {
              const canvas = canvasRef.current;
              const ctx = canvas.getContext('2d');
              canvas.width = img.width;
              canvas.height = img.height;
              ctx.drawImage(img, 0, 0);
            };
            img.src = `data:image/jpeg;base64,${data.frame}`;
          }
        }
      };

      ws.onerror = (error) => {
        console.error('WebSocket error:', error);
        setError('Connection error');
        setLoading(false);
        setStreaming(false);
      };

      ws.onclose = () => {
        console.log('WebSocket closed');
        setStreaming(false);
        setLoading(false);
      };

    } catch (err) {
      setError(err.message);
      setLoading(false);
    }
  };

  const stopStreaming = () => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setStreaming(false);
  };

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    if (selectedFile) {
      setFile(selectedFile);
      setError(null);
    }
  };

  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-2xl font-bold mb-4 flex items-center">
          <Video className="mr-2" />
          Real-time Video Detection
        </h2>

        {/* Input */}
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium mb-2">Video Path or URL</label>
            <input
              type="text"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder="C:/path/to/video.mp4 or https://www.youtube.com/watch?v=..."
              className="input"
              disabled={streaming}
            />
            <p className="text-xs text-gray-400 mt-1">
              Supports: Local files, HTTP/HTTPS URLs, YouTube URLs, RTSP streams
            </p>
          </div>

          <div>
            <label className="block text-sm font-medium mb-2">
              Confidence Threshold: {confidence.toFixed(2)}
            </label>
            <input
              type="range"
              min="0"
              max="1"
              step="0.05"
              value={confidence}
              onChange={(e) => setConfidence(parseFloat(e.target.value))}
              className="slider"
              disabled={streaming}
            />
          </div>

          {/* Control buttons */}
          <div className="flex gap-2">
            {!streaming ? (
              <button
                onClick={startStreaming}
                disabled={loading}
                className="btn-primary flex items-center justify-center"
              >
                {loading ? (
                  <>
                    <div className="animate-spin rounded-full h-4 w-4 border-2 border-white border-t-transparent mr-2"></div>
                    Preparing...
                  </>
                ) : (
                  <>
                    <Play className="w-4 h-4 mr-2" />
                    Start Detection
                  </>
                )}
              </button>
            ) : (
              <button
                onClick={stopStreaming}
                className="btn-danger flex items-center justify-center"
              >
                <Pause className="w-4 h-4 mr-2" />
                Stop
              </button>
            )}
          </div>
        </div>

        {error && <ErrorMessage message={error} />}
      </div>

      {/* Video Stream Display */}
      {(streaming || frameData) && (
        <div className="card">
          <h3 className="text-xl font-bold mb-4">Live Detection</h3>
          
          {/* Stats */}
          <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-4">
            <StatCard
              label="Progress"
              value={`${stats.frameIndex} / ${stats.totalFrames}`}
              icon={Clock}
              color="gray"
            />
            <StatCard
              label="Fire Detections"
              value={stats.fireCount}
              icon={Flame}
              color={stats.fireCount > 0 ? 'fire' : 'gray'}
            />
            <StatCard
              label="Smoke Detections"
              value={stats.smokeCount}
              icon={Wind}
              color={stats.smokeCount > 0 ? 'smoke' : 'gray'}
            />
            <StatCard
              label="Progress %"
              value={stats.totalFrames > 0 
                ? `${Math.round((stats.frameIndex / stats.totalFrames) * 100)}%` 
                : '0%'}
              icon={Activity}
              color="gray"
            />
          </div>

          {/* Progress bar */}
          {stats.totalFrames > 0 && (
            <div className="w-full bg-gray-700 rounded-full h-2 mb-4">
              <div
                className="bg-fire-600 h-2 rounded-full transition-all duration-300"
                style={{
                  width: `${(stats.frameIndex / stats.totalFrames) * 100}%`
                }}
              />
            </div>
          )}

          {/* Video canvas */}
          <div className="relative bg-black rounded-lg overflow-hidden">
            <canvas
              ref={canvasRef}
              className="w-full h-auto"
              style={{ maxHeight: '600px', objectFit: 'contain' }}
            />
            {!frameData && (
              <div className="absolute inset-0 flex items-center justify-center">
                <LoadingSpinner message="Loading video..." />
              </div>
            )}
          </div>

          {/* Alert */}
          {(stats.fireCount > 0 || stats.smokeCount > 0) && (
            <AlertBanner
              hasFire={stats.fireCount > 0}
              hasSmoke={stats.smokeCount > 0}
            />
          )}
        </div>
      )}
    </div>
  );
};
