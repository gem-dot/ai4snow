import { PrismaClient } from '@prisma/client';
import bcrypt from 'bcryptjs';

const prisma = new PrismaClient();

function required(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error('Missing seed setting: ' + name);
  return value;
}

async function main() {
  

  // 创建管理员账户
  const hashedPassword = await bcrypt.hash(required('ADMIN_PASSWORD'), 10);
  const admin = await prisma.user.upsert({
    where: { email: required('ADMIN_EMAIL') },
    update: {},
    create: {
      email: required('ADMIN_EMAIL'),
      password: hashedPassword,
      name: '管理员',
      role: 'ADMIN',
      credits: 9999,
    },
  });

  // 创建一个测试用户
  const testPassword = await bcrypt.hash(required('TEST_PASSWORD'), 10);
  const testUser = await prisma.user.upsert({
    where: { email: required('TEST_EMAIL') },
    update: {},
    create: {
      email: required('TEST_EMAIL'),
      password: testPassword,
      name: '测试用户',
      role: 'USER',
      credits: 10,
    },
  });

  
  
  
}

main()
  .catch(console.error)
  .finally(() => prisma.$disconnect());
