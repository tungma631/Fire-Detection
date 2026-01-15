import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000';

const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 300000, // 5 minutes for video processing
  headers: {
    'Content-Type': 'application/json',
  },
});

export const api = {
  // Health check
  health: () => apiClient.get('/health'),

  // Image detection
  detectImage: (path, confidence = 0.5) =>
    apiClient.get('/detect/image', { params: { path, confidence } }),

  detectFolder: (path, confidence = 0.5, extensions = 'jpg,jpeg,png') =>
    apiClient.get('/detect/folder', { params: { path, confidence, extensions } }),

  // Video detection
  detectVideo: (path, confidence = 0.5, save_output = true) =>
    apiClient.get('/detect/video', { params: { path, confidence, save_output } }),

  uploadVideo: (file, confidence = 0.5, save_output = true) => {
    const formData = new FormData();
    formData.append('file', file);
    return apiClient.post(`/detect/upload-video?confidence=${confidence}&save_output=${save_output}`, formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
    });
  },

  downloadVideo: (path) =>
    apiClient.get('/download/video', {
      params: { path },
      responseType: 'blob'
    }),

  // Camera
  listCameras: (maxTest = 5) =>
    apiClient.get('/cameras/list', { params: { max_test: maxTest } }),

  getCameraInfo: (cameraId) =>
    apiClient.get(`/cameras/${cameraId}`),

  detectFrame: (cameraId, confidence = 0.5) =>
    apiClient.get(`/detect/frame/${cameraId}`, { params: { confidence } }),

  // Stream URLs
  getStreamUrl: (cameraId, confidence = 0.5) =>
    `${API_BASE_URL}/stream/${cameraId}?confidence=${confidence}`,

  getWebSocketUrl: (cameraId, confidence = 0.5) =>
    `ws://${API_BASE_URL.replace(/^https?:\/\//, '')}/camera-ws/${cameraId}?confidence=${confidence}`,
};

export default api;
