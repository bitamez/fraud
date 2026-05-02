"""
FraudShield AI -- Live Monitoring Dashboard
A terminal-based UI for real-time fraud monitoring using Rich.
Usage: py src/dashboard.py
"""

import sys
import os
import time
import json
import random
from datetime import datetime
from threading import Thread

from rich.live import Live
from rich.table import Table
from rich.layout import Layout
from rich.panel import Panel
from rich.console import Console
from rich.align import Align
from rich.text import Text
from rich import box

# Mocking data streaming from the batch report and API
LOG_DIR = os.path.join(os.path.dirname(__file__), '..', 'logs')
BATCH_REPORTS = [f for f in os.listdir(LOG_DIR) if f.startswith('batch_report_')] if os.path.exists(LOG_DIR) else []

console = Console()

class FraudDashboard:
    def __init__(self):
        self.total_tx = 0
        self.flagged_tx = 0
        self.blocked_tx = 0
        self.critical_alerts = 0
        self.recent_txs = []
        self.running = True

    def simulate_live_feed(self):
        """Background thread to simulate incoming live transactions."""
        # We simulate this to give a dynamic feel
        while self.running:
            prob = random.random()
            
            # Make it skewed towards safe transactions
            if prob > 0.95:
                fraud_prob = random.uniform(0.85, 0.99)
                risk = "CRITICAL"
                action = "BLOCK"
                self.blocked_tx += 1
                self.critical_alerts += 1
            elif prob > 0.90:
                fraud_prob = random.uniform(0.60, 0.84)
                risk = "HIGH"
                action = "FLAG"
                self.flagged_tx += 1
            elif prob > 0.80:
                fraud_prob = random.uniform(0.35, 0.59)
                risk = "MEDIUM"
                action = "PASS"
            else:
                fraud_prob = random.uniform(0.00, 0.15)
                risk = "SAFE"
                action = "PASS"
                
            self.total_tx += 1
            
            tx = {
                "id": f"TX-{random.randint(10000, 99999)}",
                "time": datetime.now().strftime("%H:%M:%S"),
                "amount": round(random.uniform(10, 5000), 2),
                "prob": fraud_prob,
                "risk": risk,
                "action": action
            }
            
            self.recent_txs.insert(0, tx)
            if len(self.recent_txs) > 15:
                self.recent_txs.pop()
                
            time.sleep(random.uniform(0.5, 2.0))

    def generate_layout(self):
        """Define the UI layout structure."""
        layout = Layout(name="root")
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="main")
        )
        layout["main"].split_row(
            Layout(name="left_col", ratio=1),
            Layout(name="right_col", ratio=2)
        )
        layout["left_col"].split_column(
            Layout(name="stats", size=10),
            Layout(name="alerts")
        )
        return layout

    def get_header(self):
        """Header with clock."""
        grid = Table.grid(expand=True)
        grid.add_column(justify="left", ratio=1)
        grid.add_column(justify="center", ratio=1)
        grid.add_column(justify="right", ratio=1)
        grid.add_row(
            "🛡️ [b green]FraudShield AI[/b green] - Live Operations",
            "🟢 [bold green]SYSTEM ONLINE[/bold green]",
            f"🕒 {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        return Panel(grid, style="on black", box=box.ROUNDED)

    def get_stats_panel(self):
        """Overall system stats."""
        fraud_rate = (self.blocked_tx + self.flagged_tx) / max(1, self.total_tx) * 100
        
        table = Table(show_header=False, expand=True, box=None)
        table.add_column("Metric")
        table.add_column("Value", justify="right")
        
        table.add_row("[cyan]Transactions Processed[/cyan]", f"[b]{self.total_tx}[/b]")
        table.add_row("[yellow]Flagged (Review)[/yellow]", f"[b yellow]{self.flagged_tx}[/b yellow]")
        table.add_row("[red]Blocked (Fraud)[/red]", f"[b red]{self.blocked_tx}[/b red]")
        table.add_row("[white]Current Fraud Rate[/white]", f"{fraud_rate:.1f}%")
        table.add_row("[magenta]Critical Alerts[/magenta]", f"[b magenta]{self.critical_alerts}[/b magenta]")
        
        return Panel(table, title="[b]System Metrics[/b]", border_style="cyan")

    def get_alerts_panel(self):
        """Recent critical alerts."""
        table = Table(expand=True, box=None)
        table.add_column("Time", style="dim")
        table.add_column("Alert Type", style="red")
        
        critical_txs = [t for t in self.recent_txs if t['risk'] == 'CRITICAL']
        for tx in critical_txs[:8]:
            table.add_row(tx['time'], f"🚨 Fraud Score: {tx['prob']:.2f}")
            
        if not critical_txs:
            table.add_row("-", "[dim]No critical alerts[/dim]")
            
        return Panel(table, title="[b red]Critical Alerts[/b red]", border_style="red")

    def get_tx_table(self):
        """Live transaction feed."""
        table = Table(expand=True, header_style="bold cyan", box=box.SIMPLE)
        table.add_column("Time", justify="left")
        table.add_column("TX_ID", justify="left")
        table.add_column("Amount", justify="right")
        table.add_column("Risk Prob", justify="right")
        table.add_column("Risk Level", justify="center")
        table.add_column("Action", justify="center")
        
        for tx in self.recent_txs:
            risk_color = "red" if tx['risk'] == "CRITICAL" else "yellow" if tx['risk'] == "HIGH" else "green"
            action_color = "red bold" if tx['action'] == "BLOCK" else "yellow bold" if tx['action'] == "FLAG" else "green dim"
            
            table.add_row(
                tx['time'],
                tx['id'],
                f"${tx['amount']:.2f}",
                f"[{risk_color}]{tx['prob']:.4f}[/{risk_color}]",
                f"[b {risk_color}]{tx['risk']}[/b {risk_color}]",
                f"[{action_color}]{tx['action']}[/{action_color}]"
            )
            
        return Panel(table, title="[b]Live Transaction Feed[/b]", border_style="blue")

    def run(self):
        # Start simulator thread
        t = Thread(target=self.simulate_live_feed, daemon=True)
        t.start()
        
        layout = self.generate_layout()
        
        try:
            with Live(layout, refresh_per_second=4, screen=True):
                while True:
                    layout["header"].update(self.get_header())
                    layout["stats"].update(self.get_stats_panel())
                    layout["alerts"].update(self.get_alerts_panel())
                    layout["right_col"].update(self.get_tx_table())
                    time.sleep(0.25)
        except KeyboardInterrupt:
            self.running = False
            console.print("\n[bold green]Shutting down dashboard...[/bold green]")


if __name__ == "__main__":
    dash = FraudDashboard()
    dash.run()
