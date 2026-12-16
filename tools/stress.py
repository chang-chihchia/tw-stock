import asyncio
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b=await p.chromium.launch(); pg=await b.new_page(viewport={'width':1280,'height':800})
        errs=[]; pg.on('pageerror',lambda e:errs.append(str(e))); pg.on('console',lambda m:errs.append(m.text) if m.type=='error' else None)
        await pg.add_init_script("localStorage.setItem('tw-intro','1');localStorage.setItem('tw-base-mkt','1')"); await pg.goto('http://localhost:8773/'); await pg.wait_for_timeout(3000); await pg.click('.rail button[data-view=chart]'); await pg.wait_for_timeout(1000)
        box=await pg.locator('#chart').bounding_box(); cx=box['x']+box['width']/2; cy=box['y']+box['height']/2
        async def shot(n): await pg.screenshot(path=f'/tmp/st_{n}.png')
        # 1. 用滾輪大量縮小
        await pg.mouse.move(cx,cy)
        for _ in range(40): await pg.mouse.wheel(0,400)
        await pg.wait_for_timeout(500); await shot('zoomout')
        # 2. 往右拖到資料外
        await pg.add_init_script("localStorage.setItem('tw-intro','1');localStorage.setItem('tw-base-mkt','1')"); await pg.goto('http://localhost:8773/'); await pg.wait_for_timeout(3000); await pg.click('.rail button[data-view=chart]'); await pg.wait_for_timeout(1000)
        await pg.mouse.move(cx,cy); await pg.mouse.down()
        await pg.mouse.move(cx-2000,cy,steps=20); await pg.mouse.up(); await pg.wait_for_timeout(500); await shot('dragright')
        # 3. 拖價格軸
        await pg.add_init_script("localStorage.setItem('tw-intro','1');localStorage.setItem('tw-base-mkt','1')"); await pg.goto('http://localhost:8773/'); await pg.wait_for_timeout(3000); await pg.click('.rail button[data-view=chart]'); await pg.wait_for_timeout(1000)
        px=box['x']+box['width']-30
        await pg.mouse.move(px,cy); await pg.mouse.down(); await pg.mouse.move(px,cy-300,steps=10); await pg.mouse.up()
        await pg.mouse.move(cx,cy); await pg.mouse.down(); await pg.mouse.move(cx,cy+400,steps=10); await pg.mouse.up()
        await pg.wait_for_timeout(300)
        # 之後切股票
        await pg.click('#wl button[data-sid="2002"]'); await pg.wait_for_timeout(800); await shot('priceaxis')
        # 4. 快速亂點
        await pg.add_init_script("localStorage.setItem('tw-intro','1');localStorage.setItem('tw-base-mkt','1')"); await pg.goto('http://localhost:8773/'); await pg.wait_for_timeout(3000); await pg.click('.rail button[data-view=chart]'); await pg.wait_for_timeout(1000)
        for k in range(3):
            for s in ['2454','2603','2409','3481','3105']:
                await pg.click(f'#wl button[data-sid="{s}"]')
                await pg.click('#tf button[data-tf=W]'); await pg.click('#ind button[data-ind=KD]')
                await pg.click('#tf button[data-tf=M]'); await pg.click('#tf button[data-tf=D]')
                if await pg.locator('.cases button[data-ev]').count(): await pg.locator('.cases button[data-ev]').nth(2).click()
                await pg.click('#ind button[data-ind=RSI]')
        await pg.wait_for_timeout(800); await shot('rapid')
        print(errs[:10] or 'no errors'); await b.close()
asyncio.run(main())
