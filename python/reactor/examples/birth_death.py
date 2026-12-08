"""A birth-death process as a stochastic Petri net: births at rate 2, deaths at rate 1.

Each transition is a module owning a clock and a firing event; the place is a module
counting tokens as it awaits the events. A clock runs down against the external time
reference ``t`` (``-1 * d(t)``); when it reaches zero the transition fires and the clock
is re-armed with a fresh exponential delay: an arbitrary value, which the simulator draws
from the unit exponential, scaled by the mean delay. An event does not move (its rate is
``Zero()``) and fires by changing value: a transition shifts it by the firing (``e ^
fires``), and the place reads the shift with ``recv``. The place alone decides what a
firing does: a death on an empty place is ignored.
"""

from reactor import Module as compose
from reactor import Var
from reactor.event import Event
from reactor.int import Int
from reactor.real import Real
from reactor.sugar import Havoc, Module, Zero, d, expr, ite, recv

t, bclk, dclk = Var(Real([1, 1])), Var(Real([1, 1])), Var(Real([1, 1]))
bth, dth = Var(Event()), Var(Event())
n = Var(Int([1, 1]))


def exponential(rate):
    return expr(Havoc, sort=Real([1, 1])) * (1 / rate)


class Birth(Module):
    def init(self, t):
        return exponential(2.0), Havoc

    def update(self, clk, bth, t):
        fires = clk <= 0
        return ite(fires, exponential(2.0), clk), bth ^ fires

    def delay(self, clk, bth, t):
        return -1 * d(t), Zero()


class Death(Module):
    def init(self, n, t):
        return exponential(1.0), Havoc

    def update(self, clk, dth, n, t):
        fires = clk <= 0
        return ite(fires, exponential(1.0), clk), dth ^ fires

    def delay(self, clk, dth, n, t):
        return -1 * d(t), Zero()


class Place(Module):
    def init(self, bth, dth):
        return 0

    def update(self, n, bth, dth):
        born, died = recv(bth), recv(dth)
        return ite(born & ~died, n + 1, ite(died & ~born & (n != 0), n - 1, n))


birth = Birth(ctrl=(bclk, bth), extl=(t,))
death = Death(ctrl=(dclk, dth), extl=(n, t))
place = Place(ctrl=(n,), extl=(bth, dth))
system = compose(birth, death, place, hide={bclk, dclk})


def visual():
    return compose(birth, death, place, hide={bclk, dclk})
