import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const proxy = {
  '/api/reconstruction/flame': process.env.FLAME_API_TARGET || 'http://127.0.0.1:8788',
}

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
})
