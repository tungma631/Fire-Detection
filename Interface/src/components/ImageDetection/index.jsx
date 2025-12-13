import { useState } from 'react';
import { Image as ImageIcon, FolderOpen, Upload } from 'lucide-react';
import { api } from '../../services/api';
import { DetectionBadge, AlertBanner, LoadingSpinner, ErrorMessage, StatCard } from '../common';

export const ImageDetection = () => {
  const [mode, setMode] = useState('single'); // 'single' or 'folder'
  const [path, setPath] = useState('');
  const [confidence, setConfidence] = useState(0.5);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleDetect = async () => {
    if (!path.trim()) {
      setError('Please enter a path');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    try {
      const response = mode === 'single'
        ? await api.detectImage(path, confidence)
        : await api.detectFolder(path, confidence);
      
      setResult(response.data);
    } catch (err) {
      setError(err.response?.data?.detail || err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="card">
        <h2 className="text-2xl font-bold mb-4 flex items-center">
          <ImageIcon className="mr-2" />
          Image Detection
        </h2>

        {/* Mode selector */}
        <div className="flex gap-2 mb-4">
          <button
            onClick={() => setMode('single')}
            className={`px-4 py-2 rounded-lg font-medium transition-colors ${
              mode === 'single'
                ? 'bg-fire-600 text-white'
                : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
            }`}
          >
            Single Image
          </button>
          <button
            onClick={() => setMode('folder')}
            className={`px-4 py-2 rounded-lg font-medium transition-colors ${
              mode === 'folder'
                ? 'bg-fire-600 text-white'
                : 'bg-gray-700 text-gray-300 hover:bg-gray-600'
            }`}
          >
            Folder
          </button>
        </div>

        {/* Input */}
        <div className="space-y-4">
          <div>
            <label className="block text-sm font-medium mb-2">
              {mode === 'single' ? 'Image Path' : 'Folder Path'}
            </label>
            <input
              type="text"
              value={path}
              onChange={(e) => setPath(e.target.value)}
              placeholder={mode === 'single' ? 'C:/path/to/image.jpg' : 'C:/path/to/folder'}
              className="input"
            />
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
            />
          </div>

          <button
            onClick={handleDetect}
            disabled={loading}
            className="btn-primary w-full"
          >
            {loading ? 'Processing...' : 'Detect'}
          </button>
        </div>
      </div>

      {/* Error */}
      {error && <ErrorMessage message={error} />}

      {/* Loading */}
      {loading && <LoadingSpinner message="Analyzing images..." />}

      {/* Results */}
      {result && mode === 'single' && (
        <div className="card">
          <AlertBanner hasFire={result.has_fire} hasSmoke={result.has_smoke} />
          
          <div className="flex items-center justify-between mb-4">
            <h3 className="text-xl font-bold">Detection Result</h3>
            <DetectionBadge
              hasFire={result.has_fire}
              hasSmoke={result.has_smoke}
              isSafe={result.is_safe}
            />
          </div>

          <div className="grid grid-cols-2 gap-4 mb-4">
            <StatCard
              icon={ImageIcon}
              label="Total Detections"
              value={result.total_detections}
              color="gray"
            />
            <StatCard
              icon={ImageIcon}
              label="Status"
              value={result.is_safe ? 'Safe' : 'Danger'}
              color={result.is_safe ? 'safe' : 'fire'}
            />
          </div>

          {result.detections.length > 0 && (
            <div className="space-y-2">
              <h4 className="font-semibold">Detections:</h4>
              {result.detections.map((det, idx) => (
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
          )}
        </div>
      )}

      {result && mode === 'folder' && (
        <div className="card">
          <h3 className="text-xl font-bold mb-4">Batch Results</h3>
          
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
            <StatCard
              icon={ImageIcon}
              label="Total Images"
              value={result.total_images}
              color="gray"
            />
            <StatCard
              icon={ImageIcon}
              label="With Fire"
              value={result.summary.images_with_fire}
              color="fire"
            />
            <StatCard
              icon={ImageIcon}
              label="With Smoke"
              value={result.summary.images_with_smoke}
              color="smoke"
            />
            <StatCard
              icon={ImageIcon}
              label="Safe"
              value={result.summary.safe_images}
              color="safe"
            />
          </div>

          <div className="space-y-2 max-h-96 overflow-y-auto">
            {result.results.map((img, idx) => (
              <div key={idx} className="bg-gray-700 p-3 rounded-lg">
                <div className="flex items-center justify-between">
                  <span className="text-sm truncate flex-1">{img.image_path}</span>
                  <DetectionBadge
                    hasFire={img.has_fire}
                    hasSmoke={img.has_smoke}
                    isSafe={img.is_safe}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};
