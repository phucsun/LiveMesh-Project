import path from 'node:path'
import { defineConfig, searchForWorkspaceRoot } from 'vite'
import react from '@vitejs/plugin-react'

const allow = [searchForWorkspaceRoot(process.cwd()), path.resolve('../file_required'), path.resolve('../data')]
  .flatMap(p => [p.normalize('NFC'), p.normalize('NFD')])

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, fs: { allow } },
})
