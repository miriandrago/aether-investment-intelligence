import unittest
from datetime import datetime,timedelta,timezone
from german_settlement import parse_rebap,settle,TZ,compare
from aether import timestamp
import numpy as np

HEADER=";Endezeit der Viertelstunde;NRV Saldo (MW);reBAP überspeiste BK (EUR/MWh);reBAP unterspeiste BK (EUR/MWh)"
def csv_month(month):
    first=datetime.strptime(month,"%Y%m").replace(tzinfo=TZ)
    end=(first.replace(day=28)+timedelta(days=4)).replace(day=1).astimezone(timezone.utc)
    t=first.astimezone(timezone.utc);rows=[HEADER]
    while t<end:
        t+=timedelta(minutes=15); local=t.astimezone(TZ)
        label=local.strftime("%d.%m.%Y %H:%M")
        if local.hour==0 and local.minute==0: label=(local.date()-timedelta(days=1)).strftime("%d.%m.%Y")+" 24:00"
        if local.replace(fold=0).utcoffset()!=local.replace(fold=1).utcoffset(): label+=("B" if local.fold else "A")
        rows.append("reBAP;"+label+";0;-12,5;100,5")
    return "\n".join(rows).encode()
class GermanSettlementTests(unittest.TestCase):
    def test_autumn_clock_change(self):
        r=parse_rebap(csv_month("202510"),"202510")
        self.assertEqual(len(r),2980)
        keys=list(r);self.assertTrue(all(b-a==900000 for a,b in zip(keys,keys[1:])))
        self.assertEqual(r[keys[0]],(-12.5,100.5))
    def test_spring_clock_change(self):
        self.assertEqual(len(parse_rebap(csv_month("202503"),"202503")),2972)
    def test_source_spring_end_label(self):
        data=csv_month("202603").replace(b"29.03.2026 03:00;",b"29.03.2026 02:00;",1)
        r=parse_rebap(data,"202603")
        self.assertEqual(len(r),2972)
        self.assertTrue(all(b-a==900000 for a,b in zip(r,list(r)[1:])))
        bad=data.replace(b"29.03.2026 03:15;",b"29.03.2026 02:15;",1)
        with self.assertRaises(ValueError):parse_rebap(bad,"202603")
    def test_reject_broken_sequence(self):
        data=csv_month("202510").replace(b"01.10.2025 00:15",b"01.10.2025 00:30",1)
        with self.assertRaises(ValueError):parse_rebap(data,"202510")
    def test_reject_wrong_dst_suffix(self):
        data=csv_month('202510').replace(b'26.10.2025 02:00A',b'26.10.2025 02:00B',1)
        with self.assertRaises(ValueError):parse_rebap(data,'202510')
    def test_signed_cash_flow(self):
        self.assertEqual(settle(12,10,80,100,200),1000)
        self.assertEqual(settle(8,10,80,100,200),400)
        self.assertEqual(settle(8,10,80,-100,-200),1200)
    def test_matched_quarter_energy_guard(self):
        t=timestamp("2025-10-01");rows=[(t,[0]*8,100,100)]
        keys=[t+i*900000 for i in range(4)]
        with self.assertRaisesRegex(ValueError,"reconciliation"):
            compare(rows,([100],[100]),{k:30 for k in keys},{k:50 for k in keys},{k:(80,80) for k in keys})
if __name__=="__main__":unittest.main()
