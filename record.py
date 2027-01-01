"""Edited local browser capture, with held frames for reading."""
import subprocess,sys,time,io,urllib.request
from PIL import Image,ImageFont,ImageDraw
from playwright.sync_api import sync_playwright
import imageio_ffmpeg as ff
url="http://127.0.0.1:18743"
proc=subprocess.Popen([sys.executable,"-m","streamlit","run","app.py","--server.headless=true","--server.address=127.0.0.1","--server.port=18743","--browser.gatherUsageStats=false"])
try:
    for _ in range(60):
        try:
            urllib.request.urlopen(url+"/_stcore/health",timeout=1)
            break
        except OSError:
            time.sleep(1)
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page(viewport={"width":1440,"height":1000})
        page.goto(url)
        page.get_by_text("Estimated people",exact=True).wait_for(timeout=90000)
        page.wait_for_timeout(2600)
        page.screenshot(path="previewApp.png")
        video=ff.write_frames("Demo.mp4",(1440,1120),fps=2,macro_block_size=1,output_params=["-threads","2"])
        video.send(None)
        font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",25)
        def scene(title,line,seconds=12,live=False):
            for j in range(seconds if live else 1):
                im=Image.new("RGB",(1440,1120),"#0b3044")
                im.paste(Image.open(io.BytesIO(page.screenshot())),(0,0))
                draw=ImageDraw.Draw(im)
                draw.text((45,1018),title,font=font,fill="#65ded1")
                draw.text((45,1060),line,font=font,fill="white")
                assert draw.textlength(line,font=font)<1360
                frame=im.tobytes()
                for _ in range(2 if live else 2*seconds):
                    video.send(frame)
                if live: page.wait_for_timeout(600)
        scene("01    /    SmartRoom     +     ML 402331","Karam Albow and Ahmad Hammad   |   Software-only study   |   Edited screen capture with reading pauses.")
        scene("02    /    The question","Can environmental readings distinguish zero to three occupants? Our target is a January macro F1 of 0.80.")
        scene("03    /    A real failure","The opening packet has three people. The estimate is zero. Even a large score gap can be wrong.")
        page.get_by_text("Play",exact=True).first.click()
        scene("04    /    Replay in motion","The cursor advances through real January rows. Playback compresses time and keeps the source timestamps.",18,True)
        scene("05    /    Reading the chart","Compare predicted and recorded counts. Only the sensors reach the model. Recorded labels are for auditing.",15,True)
        page.get_by_text("Play",exact=True).first.click()
        page.wait_for_timeout(1300)
        page.get_by_text("Sensor status",exact=True).first.click()
        page.wait_for_timeout(800)
        page.mouse.move(1000,700)
        page.mouse.wheel(0,700)
        page.wait_for_timeout(900)
        scene("06    /    Fifteen channels","Four temperature, four light and four sound readings join one CO2 channel and two motion indicators.")
        scene("07    /    Status checks","The range check uses December extrema. Familiar individual readings can still make an unfamiliar combination.")
        page.get_by_text("Model comparison",exact=False).first.click()
        page.wait_for_timeout(800)
        page.mouse.wheel(0,850)
        page.wait_for_timeout(900)
        scene("08    /    Six classifiers","Five blocked folds use December only. A 30-minute buffer separates validation from nearby training rows.")
        scene("09    /    Selection","The linear SVM leads validation. Its January macro F1 is 0.544 compared with 0.478 for logistic regression.")
        scene("10    /    Accuracy can mislead","An empty-only rule already gets 85.6% accuracy. January contains no examples of one person.")
        scene("11    /    Deployment","A small linear SVM can respond well within the replay delay. The decision score gap is not a probability.")
        page.mouse.wheel(0,-5000)
        page.get_by_text("Manual scenario",exact=True).first.click()
        page.wait_for_timeout(1400)
        scene("12    /    Manual scenario","Switching modes hides the current reference label because an edited packet has no observed ground truth.")
        field=page.locator('input[type=number]').first
        field.fill("35")
        field.press("Enter")
        page.wait_for_timeout(1600)
        scene("13    /    Perturb a temperature","Set the first temperature to 35 degrees C. Inspect the range warning before trusting a prediction.")
        page.get_by_text("Manual scenario",exact=True).first.click()
        page.wait_for_timeout(1200)
        scene("14    /    Decision","The research target was missed. Collect independent occupied sessions across lighting and ventilation conditions.")
        scene("15    /    Source and scope","Singh and Chaudhari, UCI Room Occupancy Estimation, DOI 10.24432/C5P605, CC BY 4.0. Research demo only.")
        video.close()
        browser.close()
        print(ff.count_frames_and_secs("Demo.mp4"))
finally:
    proc.terminate()
    proc.wait()

