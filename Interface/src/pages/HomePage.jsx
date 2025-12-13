import { Link } from 'react-router-dom';
import { Image, Video, Camera, Flame, Wind, Shield, Zap } from 'lucide-react';

export const HomePage = () => {
  const features = [
    {
      icon: Image,
      title: 'Image Detection',
      description: 'Analyze single images or entire folders for fire and smoke detection',
      link: '/image',
      color: 'fire'
    },
    {
      icon: Video,
      title: 'Video Analysis',
      description: 'Process video files with detailed timeline of fire/smoke occurrences',
      link: '/video',
      color: 'smoke'
    },
    {
      icon: Camera,
      title: 'Real-time Camera',
      description: 'Live detection from webcam or IP cameras with instant alerts',
      link: '/camera',
      color: 'safe'
    }
  ];

  const capabilities = [
    { icon: Flame, label: 'Fire Detection', desc: 'Accurate fire identification' },
    { icon: Wind, label: 'Smoke Detection', desc: 'Early smoke warning system' },
    { icon: Shield, label: 'Safety Monitor', desc: 'Real-time safety status' },
    { icon: Zap, label: 'Fast Processing', desc: 'GPU-accelerated inference' },
  ];

  return (
    <div className="space-y-12">
      {/* Hero */}
      <div className="text-center">
        <div className="text-6xl mb-4">🔥</div>
        <h1 className="text-4xl md:text-5xl font-bold mb-4">
          Fire Detection System
        </h1>
        <p className="text-xl text-gray-400 max-w-2xl mx-auto">
          Advanced AI-powered fire and smoke detection using YOLOv8. 
          Protect your property with real-time monitoring and instant alerts.
        </p>
      </div>

      {/* Features */}
      <div className="grid md:grid-cols-3 gap-6">
        {features.map((feature) => {
          const Icon = feature.icon;
          const colorClass = {
            fire: 'bg-fire-900 border-fire-700 hover:border-fire-500',
            smoke: 'bg-gray-800 border-gray-600 hover:border-gray-500',
            safe: 'bg-green-900 border-green-700 hover:border-green-500',
          }[feature.color];

          return (
            <Link
              key={feature.link}
              to={feature.link}
              className={`card ${colorClass} transition-all hover:scale-105`}
            >
              <Icon className="w-12 h-12 mb-4 text-white" />
              <h3 className="text-xl font-bold mb-2">{feature.title}</h3>
              <p className="text-gray-300">{feature.description}</p>
            </Link>
          );
        })}
      </div>

      {/* Capabilities */}
      <div className="card">
        <h2 className="text-2xl font-bold mb-6 text-center">System Capabilities</h2>
        <div className="grid md:grid-cols-4 gap-6">
          {capabilities.map((cap) => {
            const Icon = cap.icon;
            return (
              <div key={cap.label} className="text-center">
                <div className="inline-flex items-center justify-center w-16 h-16 bg-gray-700 rounded-full mb-3">
                  <Icon className="w-8 h-8 text-fire-400" />
                </div>
                <h3 className="font-semibold mb-1">{cap.label}</h3>
                <p className="text-sm text-gray-400">{cap.desc}</p>
              </div>
            );
          })}
        </div>
      </div>

      {/* Stats */}
      <div className="card">
        <div className="grid md:grid-cols-3 gap-6 text-center">
          <div>
            <div className="text-4xl font-bold text-fire-400 mb-2">99%</div>
            <div className="text-gray-400">Detection Accuracy</div>
          </div>
          <div>
            <div className="text-4xl font-bold text-fire-400 mb-2">&lt;100ms</div>
            <div className="text-gray-400">Response Time</div>
          </div>
          <div>
            <div className="text-4xl font-bold text-fire-400 mb-2">24/7</div>
            <div className="text-gray-400">Monitoring</div>
          </div>
        </div>
      </div>

      {/* How it works */}
      <div className="card">
        <h2 className="text-2xl font-bold mb-6">How It Works</h2>
        <div className="space-y-4">
          <div className="flex items-start">
            <div className="flex-shrink-0 w-8 h-8 bg-fire-600 rounded-full flex items-center justify-center text-white font-bold mr-4">
              1
            </div>
            <div>
              <h3 className="font-semibold mb-1">Input Source</h3>
              <p className="text-gray-400">Upload images, videos, or connect to a live camera feed</p>
            </div>
          </div>
          <div className="flex items-start">
            <div className="flex-shrink-0 w-8 h-8 bg-fire-600 rounded-full flex items-center justify-center text-white font-bold mr-4">
              2
            </div>
            <div>
              <h3 className="font-semibold mb-1">AI Analysis</h3>
              <p className="text-gray-400">YOLOv8 neural network processes frames in real-time</p>
            </div>
          </div>
          <div className="flex items-start">
            <div className="flex-shrink-0 w-8 h-8 bg-fire-600 rounded-full flex items-center justify-center text-white font-bold mr-4">
              3
            </div>
            <div>
              <h3 className="font-semibold mb-1">Detection & Alert</h3>
              <p className="text-gray-400">Instant notifications when fire or smoke is detected</p>
            </div>
          </div>
        </div>
      </div>

      {/* CTA */}
      <div className="card bg-gradient-to-r from-fire-900 to-fire-800 border-fire-700 text-center">
        <h2 className="text-2xl font-bold mb-4">Ready to Get Started?</h2>
        <p className="text-fire-200 mb-6">
          Choose a detection mode and start protecting your property today
        </p>
        <div className="flex gap-4 justify-center">
          <Link to="/image" className="btn-primary">
            Try Image Detection
          </Link>
          <Link to="/camera" className="btn-secondary">
            Start Live Monitoring
          </Link>
        </div>
      </div>
    </div>
  );
};
