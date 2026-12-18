import dotenv from 'dotenv';
dotenv.config();

function required(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error('Missing configuration: ' + name);
  return value;
}

export const config = {
  port: parseInt(process.env.PORT || '3000', 10),
  jwtSecret: required('JWT_SECRET'),
  jwtExpiresIn: (process.env.JWT_EXPIRES_IN || '7d') as string,
  redisUrl: process.env.REDIS_URL || '',
  internalApiKey: required('INTERNAL_API_KEY'),
  uploadDir: process.env.UPLOAD_DIR || './uploads',
  // 邮件服务配置
  mail: {
    host: process.env.MAIL_HOST || 'smtp.qq.com',
    port: parseInt(process.env.MAIL_PORT || '465', 10),
    user: process.env.MAIL_USER || '',
    pass: process.env.MAIL_PASS || '',
  },
};
