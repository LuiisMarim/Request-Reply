/** @type {import('next').NextConfig} */
const nextConfig = {
  experimental: {
    appDir: true,
  },
  typescript: {
    ignoreBuildErrors: false,
  },
  eslint: {
    ignoreDuringBuilds: false,
  },
  env: {
    PYTHON_PATH: process.env.PYTHON_PATH || 'python',
    TEA_PROJECT_ROOT: process.env.TEA_PROJECT_ROOT || '../..',
  },
}

module.exports = nextConfig