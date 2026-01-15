import { useState, useEffect, useRef } from 'react';
import { Camera, RefreshCw, Play, Pause, Globe, Video } from 'lucide-react';
import { api } from '../../services/api';
import { DetectionBadge, AlertBanner, LoadingSpinner, ErrorMessage, StatCard } from '../common';

export const CameraDetection = () => {
  const [sourceType, setSourceType] = useState('webcam'); // 'webcam' | 'url'
  const [cameras, setCameras] = useState([]);
  const [selectedCamera, setSelectedCamera] = useState('');
  const [urlInput, setUrlInput] = useState('');
  const [confidence, setConfidence] = useState(0.5);
  const [loading, setLoading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState(null);
  const [detectionData, setDetectionData] = useState(null);

  const wsRef = useRef(null);
  const imgRef = useRef(null);

  useEffect(() => {
    if (sourceType === 'webcam') {
      loadCameras();
    }
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, [sourceType]);

  const loadCameras = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await api.listCameras();
      const availableCameras = response.data; // Backend returns list of CameraInfo
      setCameras(availableCameras);
      if (availableCameras.length > 0) {
        setSelectedCamera(availableCameras[0].camera_id.toString());
      }
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to load cameras');
    } finally {
      setLoading(false);
    }
  };

  const startStreaming = () => {
    let source = '';

    if (sourceType === 'webcam') {
      if (!selectedCamera) {
        setError('Please select a camera');
        return;
      }
      source = selectedCamera;
    } else {
      if (!urlInput) {
        setError('Please enter a video URL');
        return;
      }
      source = urlInput;
    }

    try {
      const wsUrl = api.getWebSocketUrl(source, confidence);
      const ws = new WebSocket(wsUrl);

      ws.onopen = () => {
        setStreaming(true);
        setError(null);
      };

      ws.onmessage = (event) => {
        const data = JSON.parse(event.data);

        if (data.error) {
          setError(data.error);
          stopStreaming();
          return;
        }

        if (data.status === 'downloading') {
          // Optional: Show downloading status
          return;
        }

        // Update image
        if (imgRef.current && data.frame) {
          imgRef.current.src = `data:image/jpeg;base64,${data.frame}`;
        }

        // Update detection data
        if (data.detection) {
          setDetectionData(data.detection);
        }
      };

      ws.onerror = () => {
        setError('WebSocket connection failed');
        stopStreaming();
      };

      ws.onclose = () => {
        setStreaming(false);
      };

      wsRef.current = ws;
    } catch (err) {
      setError('Failed to start streaming');
    }
  };

  const stopStreaming = () => {
    if (wsRef.current) {
      wsRef.current.close();
      wsRef.current = null;
    }
    setStreaming(false);
    setDetectionData(null);
  };

  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-2xl font-bold mb-4 flex items-center">
          <Camera className="mr-2" />
          Camera Detection
        </h2>

        {/* Source Type Toggle */}
        <div className="flex gap-4 mb-4 border-b border-gray-700 pb-4">
          <button
            onClick={() => { setSourceType('webcam'); stopStreaming(); }}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg transition-colors ${sourceType === 'webcam'
                ? 'bg-blue-600 text-white'
                : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
              }`}
          >
            <Video className="w-4 h-4" />
            Webcam
          </button>
          <button
            onClick={() => { setSourceType('url'); stopStreaming(); }}
            className={`flex items-center gap-2 px-4 py-2 rounded-lg transition-colors ${sourceType === 'url'
                ? 'bg-blue-600 text-white'
                : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
              }`}
          >
            <Globe className="w-4 h-4" />
            IP/URL Camera
          </button>
        </div>

        {/* Input Controls */}
        <div className="space-y-4">
          {sourceType === 'webcam' ? (
            <div className="flex gap-2">
              <select
                value={selectedCamera}
                onChange={(e) => setSelectedCamera(e.target.value)}
                className="input flex-1"
                disabled={streaming}
              >
                {cameras.length === 0 && <option value="" disabled>No cameras found</option>}
                {cameras.map((cam) => (
                  <option key={cam.camera_id} value={cam.camera_id}>
                    {cam.name} ({cam.width}x{cam.height})
                  </option>
                ))}
              </select>
              <button
                onClick={loadCameras}
                disabled={loading || streaming}
                className="btn-secondary"
                title="Refresh cameras"
              >
                <RefreshCw className={`w-5 h-5 ${loading ? 'animate-spin' : ''}`} />
              </button>
            </div>
          ) : (
            <div>
              <input
                type="text"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="Enter Video URL, RTSP Stream, or YouTube Link"
                className="input w-full"
                disabled={streaming}
              />
              <p className="text-xs text-gray-400 mt-1">Example: rtsp://user:pass@192.168.1.10:554/stream or https://youtu.be/...</p>
            </div>
          )}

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
              className="w-full"
              disabled={streaming}
            />
          </div>

          <div className="flex gap-2">
            {!streaming ? (
              <button
                onClick={startStreaming}
                disabled={(sourceType === 'webcam' && !selectedCamera) || (sourceType === 'url' && !urlInput) || loading}
                className="btn-primary flex-1 flex items-center justify-center"
              >
                <Play className="w-4 h-4 mr-2" />
                Start Detection
              </button>
            ) : (
              <button
                onClick={stopStreaming}
                className="bg-red-600 hover:bg-red-700 text-white px-4 py-2 rounded-lg font-medium transition-colors flex-1 flex items-center justify-center"
              >
                <Pause className="w-4 h-4 mr-2" />
                Stop Detection
              </button>
            )}
          </div>
        </div>
      </div>

      {/* Error */}
      {error && <ErrorMessage message={error} />}

      {/* Loading */}
      {loading && sourceType === 'webcam' && <LoadingSpinner message="Scanning for cameras..." />}

      {/* Camera Stream */}
      {streaming && (
        <div className="card">
          {detectionData && (
            <AlertBanner
              hasFire={detectionData.has_fire}
              hasSmoke={detectionData.has_smoke}
            />
          )}

          <div className="mb-4">
            <div className="bg-black rounded-lg overflow-hidden aspect-video relative">
              <img
                ref={imgRef}
                alt="Camera feed"
                className="w-full h-full object-contain"
              />
            </div>
          </div>

          {detectionData && (
            <>
              <div className="flex items-center justify-between mb-4">
                <h3 className="text-lg font-semibold">Live Detection</h3>
                <DetectionBadge
                  hasFire={detectionData.has_fire}
                  hasSmoke={detectionData.has_smoke}
                  isSafe={detectionData.is_safe}
                />
              </div>

              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-4">
                <StatCard
                  icon={Camera}
                  label="Frame"
                  value={detectionData.frame_number}
                  color="gray"
                />
                <StatCard
                  icon={Camera}
                  label="FPS"
                  value={detectionData.fps?.toFixed(1) || 'N/A'}
                  color="gray"
                />
                <StatCard
                  icon={Camera}
                  label="Detections"
                  value={detectionData.detections.length}
                  color="gray"
                />
                <StatCard
                  icon={Camera}
                  label="Status"
                  value={detectionData.is_safe ? 'Safe' : 'Danger'}
                  color={detectionData.is_safe ? 'safe' : 'fire'}
                />
              </div>

              {detectionData.detections.length > 0 && (
                <div className="space-y-2">
                  <h4 className="font-semibold">Current Detections:</h4>
                  <div className="max-h-40 overflow-y-auto space-y-2">
                    {detectionData.detections.map((det, idx) => (
                      <div key={idx} className="bg-gray-700 p-3 rounded-lg">
                        <div className="flex items-center justify-between">
                          <span className="font-medium">{det.class_name}</span>
                          <span className="text-sm text-gray-400">
                            {(det.confidence * 100).toFixed(1)}%
                          </span>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
};
