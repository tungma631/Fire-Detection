import { Flame, Wind, CircleCheck, AlertTriangle } from 'lucide-react';

export const DetectionBadge = ({ hasFire, hasSmoke, isSafe }) => {
  if (hasFire) {
    return (
      <span className="badge-fire">
        <Flame className="w-4 h-4 mr-1" />
        Fire Detected
      </span>
    );
  }
  
  if (hasSmoke) {
    return (
      <span className="badge-smoke">
        <Wind className="w-4 h-4 mr-1" />
        Smoke Detected
      </span>
    );
  }
  
  if (isSafe) {
    return (
      <span className="badge-safe">
        <CircleCheck className="w-4 h-4 mr-1" />
        Safe
      </span>
    );
  }
  
  return null;
};

export const AlertBanner = ({ hasFire, hasSmoke }) => {
  if (!hasFire && !hasSmoke) return null;

  return (
    <div className="bg-fire-900 border-l-4 border-fire-500 p-4 mb-6 rounded-lg">
      <div className="flex items-center">
        <AlertTriangle className="w-6 h-6 text-fire-400 mr-3" />
        <div>
          <h3 className="text-fire-200 font-bold text-lg">⚠️ Danger Detected!</h3>
          <p className="text-fire-300 text-sm mt-1">
            {hasFire && hasSmoke && 'Fire and smoke detected in the scene.'}
            {hasFire && !hasSmoke && 'Fire detected in the scene.'}
            {!hasFire && hasSmoke && 'Smoke detected in the scene.'}
          </p>
        </div>
      </div>
    </div>
  );
};

export const StatCard = ({ icon: Icon, label, value, color = 'gray' }) => {
  const colorClasses = {
    fire: 'bg-fire-900 border-fire-700 text-fire-200',
    smoke: 'bg-gray-800 border-gray-600 text-gray-200',
    safe: 'bg-green-900 border-green-700 text-green-200',
    gray: 'bg-gray-800 border-gray-700 text-gray-200',
  };

  return (
    <div className={`card ${colorClasses[color]}`}>
      <div className="flex items-center justify-between">
        <div>
          <p className="text-sm opacity-80">{label}</p>
          <p className="text-2xl font-bold mt-1">{value}</p>
        </div>
        <Icon className="w-10 h-10 opacity-50" />
      </div>
    </div>
  );
};

export const LoadingSpinner = ({ message = 'Processing...' }) => (
  <div className="flex flex-col items-center justify-center p-8">
    <div className="animate-spin rounded-full h-12 w-12 border-4 border-fire-500 border-t-transparent mb-4"></div>
    <p className="text-gray-400">{message}</p>
  </div>
);

export const ErrorMessage = ({ message }) => (
  <div className="bg-red-900 border border-red-700 text-red-200 px-4 py-3 rounded-lg">
    <p className="font-medium">Error</p>
    <p className="text-sm mt-1">{message}</p>
  </div>
);
