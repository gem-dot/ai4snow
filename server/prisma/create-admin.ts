import { PrismaClient } from '@prisma/client';
import bcrypt from 'bcryptjs';

const prisma = new PrismaClient();

function required(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error('Missing seed setting: ' + name);
  return value;
}

async function main() {
  const email = required('ADMIN_EMAIL');
  const password = required('ADMIN_PASSWORD');
  const hashedPassword = await bcrypt.hash(password, 10);

  

  const user = await prisma.user.upsert({
    where: { email },
    update: {
      role: 'ADMIN',
      password: hashedPassword,
    },
    create: {
      email,
      name: '超级管理员',
      password: hashedPassword,
      role: 'ADMIN',
      credits: 9999,
    },
  });

  
  
  
}

main()
  .catch((e) => {
    console.error('❌ 创建失败:', e);
    process.exit(1);
  })
  .finally(async () => {
    await prisma.$disconnect();
  });
