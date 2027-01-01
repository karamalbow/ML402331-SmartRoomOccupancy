from streamlit.testing.v1 import AppTest
t=AppTest.from_file("app.py",default_timeout=40).run()
assert not t.exception,t.exception
print([x.value for x in t.metric])
t.sidebar.slider[0].set_value(100).run()
assert not t.exception
t.sidebar.toggle[0].set_value(True).run()
assert not t.exception
print([x.value for x in t.metric])
t.sidebar.toggle[0].set_value(False).run()
t.sidebar.toggle[1].set_value(True).run()
assert not t.exception
print(t.session_state["cursor"])
