FROM node:16-alpine

WORKDIR /app

# Copy package files
COPY package.json package-lock.json ./

# Install dependencies
RUN npm ci

# Copy application code
COPY . .

# Build app
RUN npm run build

# Expose port
EXPOSE 3000

# Start application
CMD ["npm", "start"]
