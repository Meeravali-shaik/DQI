import openml
try:
    suite = openml.study.get_suite(suite_id=99)
    print("Attributes of suite:", dir(suite))
    if hasattr(suite, 'tasks'):
        print("Suite has 'tasks' attribute:", suite.tasks[:5])
    if hasattr(suite, 'task_ids'):
        print("Suite has 'task_ids' attribute:", suite.task_ids[:5])
except Exception as e:
    print(e)
