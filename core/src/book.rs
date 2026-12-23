//! Positions, cash and P&L. Plain arrays, because strategies read them directly.

use crate::bits::Bits;
use crate::instrument::Instrument;
use crate::report::Fill;

pub struct Book {
    pub qty: Vec<f64>,
    pub avg_price: Vec<f64>,
    pub mark: Vec<f64>,
    /// The best quotes we see. Only in runs on events.
    pub bid: Vec<f64>,
    pub ask: Vec<f64>,
    pub bid_size: Vec<f64>,
    pub ask_size: Vec<f64>,
    /// When the position was opened (ns), 0 when flat.
    pub opened: Vec<i64>,
    /// Open orders per instrument, those on their way included.
    pub resting: Vec<i64>,
    /// Signed quantity of market orders sent and not yet filled.
    pub coming: Vec<f64>,
    /// Signed cash paid and received by trading: price P&L is this plus the value held.
    pub traded: Vec<f64>,
    pub funding: Vec<f64>,
    pub fees: Vec<f64>,
    /// Paid through spread and impact, already inside the fill prices.
    pub slippage: Vec<f64>,
    /// Money paid in and moved in less what was moved out, per account, in the account's currency.
    pub deposits: Vec<f64>,
    /// Money on its way to the account, in no equity yet but in `worth`.
    pub arriving: Vec<f64>,
    pub equity: Vec<f64>,
    /// What one unit of each account's currency is worth in the reporting currency.
    pub rate: Vec<f64>,
    /// All accounts in the reporting currency.
    pub worth: Vec<f64>,
    /// Per account, how many orders, and quotes of how many instruments, may be sent now; infinite without a limit.
    pub orders_left: Vec<f64>,
    pub quotes_left: Vec<f64>,
    /// The account that holds each instrument.
    account: Vec<usize>,
    /// Per account, the instrument whose mark converts it to the reporting currency.
    converter: Vec<Option<usize>>,
    /// Instruments that ever traded: the others add nothing to equity.
    traded_once: Bits,
}

impl Book {
    pub fn new(account: Vec<usize>, capital: &[f64], converter: Vec<Option<usize>>) -> Self {
        let n = account.len();
        Book {
            qty: vec![0.0; n],
            avg_price: vec![0.0; n],
            mark: vec![f64::NAN; n],
            bid: vec![f64::NAN; n],
            ask: vec![f64::NAN; n],
            bid_size: vec![0.0; n],
            ask_size: vec![0.0; n],
            opened: vec![0; n],
            resting: vec![0; n],
            coming: vec![0.0; n],
            traded: vec![0.0; n],
            funding: vec![0.0; n],
            fees: vec![0.0; n],
            slippage: vec![0.0; n],
            deposits: capital.to_vec(),
            arriving: vec![0.0; capital.len()],
            equity: capital.to_vec(),
            rate: vec![1.0; capital.len()],
            worth: vec![0.0],
            orders_left: vec![f64::INFINITY; capital.len()],
            quotes_left: vec![f64::INFINITY; capital.len()],
            account,
            converter,
            traded_once: Bits::new(n),
        }
    }

    pub fn fill(&mut self, spec: &Instrument, fill: &Fill) {
        let (i, qty, price) = (fill.instrument, fill.qty, fill.price);
        let before = self.qty[i];
        let after = spec.settle_dust(before + qty);
        if before * after <= 0.0 {
            self.avg_price[i] = if after == 0.0 { 0.0 } else { price };
            self.opened[i] = if after == 0.0 { 0 } else { fill.time };
        } else if after.abs() > before.abs() {
            let paid = |p: f64| if spec.inverse { 1.0 / p } else { p };
            let average = (paid(self.avg_price[i]) * before + paid(price) * qty) / after;
            self.avg_price[i] = paid(average);
        }
        self.qty[i] = after;
        self.traded[i] -= qty * spec.worth(price);
        self.fees[i] += fill.fee;
        self.slippage[i] += fill.slippage;
        self.traded_once.set(i, true);
        if self.mark[i].is_nan() {
            self.mark[i] = price;
        }
    }

    /// `qty` pays `rate` of its notional; a positive rate is paid by longs. Returns what we received.
    pub fn pay_funding(&mut self, i: usize, spec: &Instrument, qty: f64, rate: f64) -> f64 {
        if qty == 0.0 || !self.mark[i].is_finite() {
            return 0.0;
        }
        let received = -qty.signum() * spec.notional(qty, self.mark[i]) * rate;
        self.funding[i] += received;
        received
    }

    /// Instruments that hold something or ever traded count in the equity again.
    pub fn resume(&mut self) {
        for i in 0..self.qty.len() {
            self.traded_once.set(i, self.qty[i] != 0.0 || self.traded[i] != 0.0);
        }
    }

    pub fn accounts(&self) -> &[usize] {
        &self.account
    }

    pub fn same_currency(&self, a: usize, b: usize) -> bool {
        b < self.converter.len() && self.converter[a] == self.converter[b]
    }

    pub fn price_pnl(&self, i: usize, spec: &Instrument) -> f64 {
        if self.qty[i] == 0.0 {
            self.traded[i]
        } else {
            self.traded[i] + self.qty[i] * spec.worth(self.mark[i])
        }
    }

    pub fn revalue(&mut self, specs: &[Instrument]) {
        self.equity.copy_from_slice(&self.deposits);
        for i in self.traded_once.iter() {
            self.equity[self.account[i]] += self.price_pnl(i, &specs[i]) + self.funding[i] + self.fees[i];
        }
        for (rate, converter) in self.rate.iter_mut().zip(&self.converter) {
            *rate = converter.map_or(1.0, |i| self.mark[i]);
        }
        let owned = self.equity.iter().zip(&self.arriving).map(|(e, a)| e + a);
        self.worth[0] = owned.zip(&self.rate).map(|(money, rate)| money * rate).sum();
    }
}
