import tempfile
import unittest
from pathlib import Path
from agent.store import AgentStore

class ControlRaceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.store=AgentStore(Path(self.temp.name)/'test.sqlite')
    def test_queued_cancel_is_terminal_and_idempotent(self):
        self.store.create_job('x','v')
        self.assertEqual(self.store.request_cancel('x')['state'],'cancelled')
        self.assertEqual(self.store.request_cancel('x')['state'],'cancelled')
        self.assertFalse(self.store.update_job('x','running'))
        self.assertFalse(self.store.update_job('x','completed'))
        self.assertEqual(self.store.get_job('x')['state'],'cancelled')
    def test_completion_cancel_race_and_late_worker(self):
        self.store.create_job('x','v');self.store.update_job('x','running')
        self.assertEqual(self.store.request_cancel('x')['state'],'running')
        self.assertFalse(self.store.update_job('x','completed'))
        self.assertTrue(self.store.update_job('x','cancelled'))
        self.assertFalse(self.store.update_job('x','completed'))
        self.store.create_job('y','v');self.store.update_job('y','running');self.store.update_job('y','completed')
        y=self.store.request_cancel('y')
        self.assertEqual(y['state'],'completed');self.assertEqual(y['cancel_requested'],0)

    def test_concurrent_cancel_complete_preserves_first_terminal(self):
        import threading
        for i in range(20):
            key=f'race{i}';self.store.create_job(key,'v');self.store.update_job(key,'running')
            barrier=threading.Barrier(2)
            def finish(): barrier.wait();self.store.update_job(key,'completed')
            def cancel(): barrier.wait();self.store.request_cancel(key)
            threads=[threading.Thread(target=finish),threading.Thread(target=cancel)]
            for t in threads:t.start()
            for t in threads:t.join()
            row=self.store.get_job(key)
            if row['cancel_requested']:
                self.assertNotEqual(row['state'],'completed')
                self.store.update_job(key,'cancelled')
                self.assertFalse(self.store.update_job(key,'completed'))
            else:
                self.assertEqual(row['state'],'completed')

if __name__ == '__main__':unittest.main()
