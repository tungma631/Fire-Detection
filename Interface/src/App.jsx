import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import { Layout } from './components/Layout';
import { HomePage } from './pages/HomePage';
import { ImageDetection } from './components/ImageDetection';
import { VideoDetection } from './components/VideoDetection';
import { CameraDetection } from './components/CameraDetection';

function App() {
  return (
    <Router>
      <Layout>
        <Routes>
          <Route path="/" element={<HomePage />} />
          <Route path="/image" element={<ImageDetection />} />
          <Route path="/video" element={<VideoDetection />} />
          <Route path="/camera" element={<CameraDetection />} />
        </Routes>
      </Layout>
    </Router>
  );
}

export default App;
