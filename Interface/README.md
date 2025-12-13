# Fire Detection Frontend

React + Vite + TailwindCSS frontend for Fire Detection System

## Setup

1. Install dependencies:
```bash
npm install
```

2. Start development server:
```bash
npm run dev
```

3. Build for production:
```bash
npm run build
```

## Configuration

Create `.env` file (optional):
```
VITE_API_URL=http://localhost:8000
```

Default API URL is `http://localhost:8000`

## Features

- 🖼️ **Image Detection** - Single image or batch folder processing
- 🎥 **Video Analysis** - Upload or specify video path
- 📹 **Live Camera** - Real-time detection with WebSocket
- 🎨 **Modern UI** - Tailwind CSS with dark theme
- ⚡ **Fast** - Vite for instant HMR

## Project Structure

```
src/
├── components/
│   ├── common/           # Reusable UI components
│   ├── ImageDetection/   # Image detection page
│   ├── VideoDetection/   # Video detection page
│   ├── CameraDetection/  # Camera detection page
│   └── Layout/           # App layout & navigation
├── pages/
│   └── HomePage.jsx      # Landing page
├── services/
│   └── api.js            # API client
├── App.jsx               # Main app component
├── main.jsx              # Entry point
└── index.css             # Global styles
```

## Development

- Frontend runs on `http://localhost:3000`
- API proxy configured to `http://localhost:8000`
- Hot reload enabled

## Tech Stack

- React 18
- Vite
- TailwindCSS
- React Router
- Axios
- Lucide Icons
