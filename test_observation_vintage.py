import unittest
from observation_vintage import available_observations,utc

class VintageGateTests(unittest.TestCase):
    def row(self,publication,quantity=10,unit="A"):
        return {"nationalGridBmUnitId":unit,"halfHourEndTime":"2026-11-15T00:30:00Z","publishTime":publication,"quantity":quantity}
    def test_point_in_time_revisions(self):
        rows=[self.row("2026-11-20T12:00:00Z",10),self.row("2026-11-23T12:00:00Z",12),self.row("2026-11-18T12:00:00Z",8),self.row(None,99)]
        chosen,diag=available_observations(rows,"2026-11-21T00:00:00Z")
        self.assertEqual(next(iter(chosen.values()))[1],10.)
        self.assertEqual(diag["after_cutoff"],1)
        self.assertEqual(diag["missing_publish_time"],1)
    def test_signed_quantities_and_timezone(self):
        chosen,diag=available_observations([self.row("2026-11-20T13:00:00+01:00",-4),self.row("2026-11-20T12:00:00",-5,"B")],"2026-11-20T12:00:00Z")
        self.assertEqual(next(iter(chosen.values()))[1],-4.)
        self.assertEqual(diag["invalid"],1)
        with self.assertRaises(ValueError):utc("2026-11-20")
    def test_conflicting_revision(self):
        with self.assertRaises(ValueError):
            available_observations([self.row("2026-11-20T12:00:00Z",1),self.row("2026-11-20T12:00:00Z",2)],"2026-11-21T00:00:00Z")
    def test_older_conflict_order_independent(self):
        rows=[self.row("2026-11-19T12:00:00Z",1),self.row("2026-11-19T12:00:00Z",2),self.row("2026-11-20T12:00:00Z",3)]
        from itertools import permutations
        for order in permutations(rows):
            with self.assertRaises(ValueError):
                available_observations(order,"2026-11-21T00:00:00Z")
    def test_invalid_and_duplicate(self):
        r=self.row("2026-11-20T12:00:00Z")
        chosen,diag=available_observations([r,r,self.row("2026-11-14T12:00:00Z"),self.row("2026-11-20T12:00:00Z",float("nan"))],"2026-11-21T00:00:00Z")
        self.assertEqual(diag["unique_observations"],1)
        self.assertEqual(diag["invalid"],2)

if __name__=="__main__":unittest.main()
