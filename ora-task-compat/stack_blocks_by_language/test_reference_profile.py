"""Trajectory checks on a declared analytic drive; real PhysX remains required."""
import unittest
import numpy as np
from tracked_control import advance_reference,DT,SPEED,ACCELERATION,TRACKING_LIMIT


class ReferenceProfile(unittest.TestCase):
    def test_trapezoid_limits_and_termination(self):
        alpha=rate=0.;previous=0.;rates=[]
        for _ in range(500):
            alpha,rate=advance_reference(alpha,rate,1.6,0.)
            self.assertGreaterEqual(alpha,previous);self.assertLessEqual(alpha,1.)
            self.assertLessEqual(rate,SPEED+1e-10);rates.append(rate);previous=alpha
            if alpha==1:break
        self.assertEqual(alpha,1.);self.assertLess(len(rates),260)
        # Final clipped endpoint can reduce speed faster during the final tiny
        # remainder; acceleration into motion remains explicitly bounded.
        self.assertLessEqual(max(np.diff([0.,*rates])),ACCELERATION*DT+1e-10)
        self.assertEqual(advance_reference(1.,0.,1.6,0.),(1.,0.))

    def test_feedforward_prevents_gate_pause_in_first_order_drive(self):
        # Overdamped position drive qdot=(command-q)/tau. With tau=D/K=.05s,
        # velocity feedforward is tau*reference_rate. Integrate the same ten
        # linearly interpolated setpoints per native tick, without Isaac/LLM.
        q=alpha=rate=previous_command=0.;peak=0.;stops=0
        for tick in range(300):
            error=abs(alpha*1.6-q);alpha,rate=advance_reference(alpha,rate,1.6,error)
            command=alpha*1.6+.05*rate
            for step in range(1,11):
                target=previous_command+(command-previous_command)*step/10
                q=target+(q-target)*np.exp(-.004/.05)
            previous_command=command;peak=max(peak,error)
            stops+=error>=TRACKING_LIMIT
            if alpha==1 and abs(q-1.6)<.004:break
        self.assertEqual(alpha,1.);self.assertLess(tick,260);self.assertEqual(stops,0)
        self.assertLess(peak,TRACKING_LIMIT)

    def test_excess_error_brakes_reference(self):
        alpha=.5;rate=SPEED
        for _ in range(20):alpha,rate=advance_reference(alpha,rate,1.6,.02)
        self.assertEqual(rate,0.);self.assertLess(alpha,.55)


if __name__=='__main__':unittest.main(verbosity=2)
