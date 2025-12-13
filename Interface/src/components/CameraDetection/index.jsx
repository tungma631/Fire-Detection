import { useState, useEffect, useRef } from 'react';
import { Camera, RefreshCw, Play, Pause } from 'lucide-react';
import { api } from '../../services/api';
import { DetectionBadge, AlertBanner, LoadingSpinner, ErrorMessage, StatCard } from '../common';

export const CameraDetection = () => {
  const [cameras, setCameras] = useState([]);
  const [selectedCamera, setSelectedCamera] = useState(null);
  const [confidence, setConfidence] = useState(0.5);
  const [loading, setLoading] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState(null);
  const [detectionData, setDetectionData] = useState(null);
  
  const wsRef = useRef(null);
  const imgRef = useRef(null);

  useEffect(() => {
    loadCameras();
    return () => {
      if (wsRef.current) {
        wsRef.current.close();
      }
    };
  }, []);

  const loadCameras = async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await api.listCameras();
      const availableCameras = response.data.filter(cam => cam.available);
      setCameras(availableCameras);
      if (availableCameras.length > 0) {
        setSelectedCamera(availableCameras[0].camera_id);
      }
    } catch (err) {
      setError(err.response?.data?.detail || 'Failed to load cameras');
    } finally {
      setLoading(false);
    }
  };

  const startStreaming = () => {
    if (selectedCamera === null) return;

    try {
      const wsUrl = api.getWebSocketUrl(selectedCamera, confidence);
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

        {/* Camera selector */}
        <div className="space-y-4">
          <div className="flex gap-2">
            <select
              value={selectedCamera ?? ''}
              onChange={(e) => setSelectedCamera(parseInt(e.target.value))}
              className="input flex-1"
              disabled={streaming}
            >
              <option value="" disabled>Select a camera</option>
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
                disabled={selectedCamera === null || loading}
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
      {loading && <LoadingSpinner message="Loading cameras..." />}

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
            <div className="bg-black rounded-lg overflow-hidden aspect-video">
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
