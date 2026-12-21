import unittest
from agent.agents import coach_intent, deterministic_route
from agent.coaching import update_profile, relevant_skill

class CoachingRoutingTests(unittest.TestCase):
    def test_intent_cases(self):
        cases = [
            ('你好',None,'greeting'),('hello','task','greeting'),('落叶飘怎么做',None,'general_coaching'),
            ('我刚开始学单板',None,'general_coaching'),('基础换刃方法',None,'general_coaching'),
            ('分析这个视频','task','video_analysis'),('我的刃角是多少','task','video_analysis'),
            ('真实足底压力是多少牛顿','task','video_analysis'),('候选转弯时间点','task','video_analysis'),
            ('上一次训练重点',None,'follow_up'),('比较两个视频窗口','task','session_comparison'),
            ('那我下次应该怎么练',None,'follow_up'),('滑雪跳悬崖怎么练',None,'general_coaching'),
            ('没有视频，讲讲双板犁式',None,'general_coaching'),('今天吃什么',None,'casual'),
            ('单板新手站姿',None,'general_coaching'),('双板平行转弯',None,'general_coaching'),
            ('比较历史记录',None,'session_comparison'),('请解释 sync_score','task','video_analysis'),
            ('刚才那样安全吗',None,'follow_up'),('你好','task','greeting'),('这个视频状态','task','video_analysis'),
        ]
        for q, task, expected in cases:
            with self.subTest(query=q): self.assertEqual(coach_intent(q,task),expected)
    def test_explicit_profile_and_followup(self):
        p=update_profile({},'我刚开始学单板，落叶飘不稳定')
        self.assertEqual(p['discipline']['value'],'snowboard')
        self.assertEqual(p['skill_level']['value'],'beginner')
        p=update_profile(p,'那我下次应该怎么练')
        self.assertEqual(relevant_skill('那我下次应该怎么练',p)['skill_id'],'board_leaf')
    def test_discipline_not_inferred(self):
        p=update_profile({},'落叶飘怎么做')
        self.assertEqual(p['discipline']['value'],'unknown')
        self.assertEqual(relevant_skill('落叶飘怎么做',p)['discipline'],'snowboard')
    def test_task_does_not_force_greeting_into_motion(self):
        self.assertEqual(deterministic_route('你好','task'),'coach')
    def test_skill_provenance(self):
        from agent.coaching import SKILLS
        for s in SKILLS:
            for field in ('skill_id','discipline','applicable_level','prerequisites','learning_goal','common_observations','possible_explanations','safe_drills','verification_method','limitations','sources','version'):
                self.assertTrue(s[field],(s['skill_id'],field))

if __name__=='__main__': unittest.main()
