//+------------------------------------------------------------------+
//|                                            TTradesFractalEA.mq5 |
//|   Pont MetaTrader 5 <-> serveur Python (modele fractal TTrades) |
//|   Protocole ligne simple : REQ|... -> SIG|ACTION|entry|sl|tp|id |
//+------------------------------------------------------------------+
#property copyright "TTrades fractal model bridge"
#property version   "1.00"
#property strict

#include <Trade/Trade.mqh>

input string          InpSymbols        = "EURUSD,GBPUSD,EURGBP,USDJPY,XAUUSD";
input ENUM_TIMEFRAMES InpTimeframe      = PERIOD_M15;
input int             InpBars           = 600;
input string          InpHost           = "127.0.0.1";
input int             InpPort           = 8888;
input int             InpSocketTimeoutMs= 4000;
input double          InpRiskPercent    = 1.0;
input double          InpMaxLots        = 5.0;
input bool            InpOneTradePerSymbol = true;
input long            InpMagic          = 20241209;
input int             InpTimerSeconds   = 3;
input int             InpDigitsPrice    = 8;

CTrade   trade;
datetime g_lastBar[];
string   g_symbols[];
int      g_symbolCount = 0;

//+------------------------------------------------------------------+
int OnInit()
{
   trade.SetExpertMagicNumber(InpMagic);
   trade.SetDeviationInPoints(20);

   g_symbolCount = StringSplit(InpSymbols, ',', g_symbols);
   if(g_symbolCount <= 0)
   {
      Print("Aucun symbole configure");
      return(INIT_PARAMETERS_INCORRECT);
   }
   ArrayResize(g_lastBar, g_symbolCount);
   for(int i = 0; i < g_symbolCount; i++)
   {
      StringTrimLeft(g_symbols[i]);
      StringTrimRight(g_symbols[i]);
      g_lastBar[i] = 0;
      SymbolSelect(g_symbols[i], true);
   }
   EventSetTimer(InpTimerSeconds);
   PrintFormat("TTrades EA demarre : %d symboles, serveur %s:%d", g_symbolCount, InpHost, InpPort);
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   EventKillTimer();
   Comment("");
}

void OnTimer()
{
   string status = "";
   for(int i = 0; i < g_symbolCount; i++)
   {
      string res = ProcessSymbol(g_symbols[i], i);
      status += g_symbols[i] + ": " + res + "\n";
   }
   Comment("TTrades fractal EA\n" + status);
}

//+------------------------------------------------------------------+
string ProcessSymbol(string symbol, int idx)
{
   datetime barTime = iTime(symbol, InpTimeframe, 0);
   if(barTime == 0)
      return("pas de donnees");
   bool newBar = (barTime != g_lastBar[idx]);

   if(!newBar && !HasOpenTicket(symbol))
      return("attente nouvelle bougie");

   MqlRates rates[];
   ArraySetAsSeries(rates, false);
   int copied = CopyRates(symbol, InpTimeframe, 1, InpBars, rates);
   if(copied < 100)
      return("historique insuffisant (" + IntegerToString(copied) + ")");

   string request = BuildRequest(symbol, rates, copied);
   string response = SendRequest(request);
   if(StringLen(response) == 0)
      return("serveur injoignable");

   return HandleResponse(symbol, response);
}

//+------------------------------------------------------------------+
string BuildRequest(string symbol, MqlRates &rates[], int count)
{
   int tfMinutes = (int)PeriodSeconds(InpTimeframe) / 60;
   string req = "REQ|" + symbol + "|" + IntegerToString(tfMinutes) + "|" +
                IntegerToString(count) + "|";
   for(int i = 0; i < count; i++)
   {
      if(i > 0) req += ";";
      req += IntegerToString((long)rates[i].time) + "," +
             DoubleToString(rates[i].open,  InpDigitsPrice) + "," +
             DoubleToString(rates[i].high,  InpDigitsPrice) + "," +
             DoubleToString(rates[i].low,   InpDigitsPrice) + "," +
             DoubleToString(rates[i].close, InpDigitsPrice) + "," +
             IntegerToString((long)rates[i].tick_volume);
   }
   return req;
}

//+------------------------------------------------------------------+
string SendRequest(string request)
{
   int sock = SocketCreate();
   if(sock == INVALID_HANDLE)
      return("");
   if(!SocketConnect(sock, InpHost, InpPort, InpSocketTimeoutMs))
   {
      SocketClose(sock);
      return("");
   }

   string msg = request + "\n";
   uchar data[];
   int len = StringToCharArray(msg, data, 0, StringLen(msg), CP_UTF8);
   if(SocketSend(sock, data, len) != len)
   {
      SocketClose(sock);
      return("");
   }

   string response = "";
   ulong t0 = GetTickCount();
   while(!IsStopped() && (GetTickCount() - t0) < (ulong)InpSocketTimeoutMs)
   {
      uint avail = SocketIsReadable(sock);
      if(avail > 0)
      {
         uchar buf[];
         int r = SocketRead(sock, buf, avail, 500);
         if(r > 0)
            response += CharArrayToString(buf, 0, r, CP_UTF8);
         if(StringFind(response, "\n") >= 0)
            break;
      }
      else
         Sleep(20);
   }
   SocketClose(sock);

   int nl = StringFind(response, "\n");
   if(nl >= 0)
      response = StringSubstr(response, 0, nl);
   return response;
}

//+------------------------------------------------------------------+
string HandleResponse(string symbol, string response)
{
   string parts[];
   if(StringSplit(response, '|', parts) < 2)
      return("reponse invalide: " + response);

   if(parts[0] == "ERR")
      return("erreur serveur: " + response);
   if(parts[0] != "SIG")
      return("reponse inattendue: " + response);

   if(parts[1] == "NONE")
   {
      CancelPendings(symbol);
      return("aucun signal");
   }

   if(ArraySize(parts) < 6)
      return("signal incomplet");

   string action   = parts[1];
   double entry    = StringToDouble(parts[2]);
   double sl       = StringToDouble(parts[3]);
   double tp       = StringToDouble(parts[4]);
   string signalId = parts[5];

   if(HasTicketWithComment(symbol, signalId))
      return("signal deja place (" + signalId + ")");

   if(!ExecuteSignal(symbol, action, entry, sl, tp, signalId))
      return("echec execution " + action);

   return(action + " place @ " + DoubleToString(entry, 5) + " sl " +
          DoubleToString(sl, 5) + " tp " + DoubleToString(tp, 5));
}

//+------------------------------------------------------------------+
bool ExecuteSignal(string symbol, string action, double entry, double sl, double tp, string signalId)
{
   int    digits    = (int)SymbolInfoInteger(symbol, SYMBOL_DIGITS);
   double point     = SymbolInfoDouble(symbol, SYMBOL_POINT);
   double ask       = SymbolInfoDouble(symbol, SYMBOL_ASK);
   double bid       = SymbolInfoDouble(symbol, SYMBOL_BID);
   double stopLevel = (double)SymbolInfoInteger(symbol, SYMBOL_TRADE_STOPS_LEVEL) * point;

   entry = NormalizeDouble(entry, digits);
   sl    = NormalizeDouble(sl, digits);
   tp    = NormalizeDouble(tp, digits);

   double refPrice = (StringFind(action, "BUY") == 0) ? ask : bid;
   double lots = CalcLots(symbol, entry, sl);
   if(lots <= 0)
   {
      Print(symbol, ": taille de lot nulle (risque trop faible ?)");
      return(false);
   }

   CancelPendings(symbol);
   if(InpOneTradePerSymbol && HasOpenPosition(symbol))
      return(true);

   bool ok = false;
   if(action == "BUY_LIMIT")
   {
      if(entry <= ask - stopLevel)
         ok = trade.BuyLimit(lots, entry, symbol, sl, tp, ORDER_TIME_GTC, 0, signalId);
      else if(sl < bid)
         ok = trade.Buy(lots, symbol, 0, sl, tp, signalId);
   }
   else if(action == "SELL_LIMIT")
   {
      if(entry >= bid + stopLevel)
         ok = trade.SellLimit(lots, entry, symbol, sl, tp, ORDER_TIME_GTC, 0, signalId);
      else if(sl > ask)
         ok = trade.Sell(lots, symbol, 0, sl, tp, signalId);
   }
   else if(action == "BUY" && sl < bid)
      ok = trade.Buy(lots, symbol, 0, sl, tp, signalId);
   else if(action == "SELL" && sl > ask)
      ok = trade.Sell(lots, symbol, 0, sl, tp, signalId);

   if(!ok)
      Print(symbol, ": ordre refuse -> ", trade.ResultRetcodeDescription());
   return(ok);
}

//+------------------------------------------------------------------+
double CalcLots(string symbol, double entry, double sl)
{
   double riskAmount = AccountInfoDouble(ACCOUNT_BALANCE) * InpRiskPercent / 100.0;
   double tickValue  = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSize   = SymbolInfoDouble(symbol, SYMBOL_TRADE_TICK_SIZE);
   double slDistance = MathAbs(entry - sl);

   if(tickValue <= 0 || tickSize <= 0 || slDistance <= 0)
      return(0);

   double lossPerLot = slDistance / tickSize * tickValue;
   if(lossPerLot <= 0)
      return(0);

   double lots   = riskAmount / lossPerLot;
   double step   = SymbolInfoDouble(symbol, SYMBOL_VOLUME_STEP);
   double minLot = SymbolInfoDouble(symbol, SYMBOL_VOLUME_MIN);
   double maxLot = MathMin(SymbolInfoDouble(symbol, SYMBOL_VOLUME_MAX), InpMaxLots);

   if(step > 0)
      lots = MathFloor(lots / step) * step;
   if(lots < minLot)
      return(0);
   return(MathMin(lots, maxLot));
}

//+------------------------------------------------------------------+
bool HasOpenPosition(string symbol)
{
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) == symbol &&
         PositionGetInteger(POSITION_MAGIC) == InpMagic)
         return(true);
   }
   return(false);
}

bool HasOpenTicket(string symbol)
{
   if(HasOpenPosition(symbol))
      return(true);
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) == symbol &&
         OrderGetInteger(ORDER_MAGIC) == InpMagic)
         return(true);
   }
   return(false);
}

bool HasTicketWithComment(string symbol, string signalId)
{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) == symbol &&
         OrderGetInteger(ORDER_MAGIC) == InpMagic &&
         StringFind(OrderGetString(ORDER_COMMENT), signalId) >= 0)
         return(true);
   }
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) == symbol &&
         PositionGetInteger(POSITION_MAGIC) == InpMagic &&
         StringFind(PositionGetString(POSITION_COMMENT), signalId) >= 0)
         return(true);
   }
   return(false);
}

void CancelPendings(string symbol)
{
   for(int i = OrdersTotal() - 1; i >= 0; i--)
   {
      ulong ticket = OrderGetTicket(i);
      if(ticket == 0) continue;
      if(OrderGetString(ORDER_SYMBOL) == symbol &&
         OrderGetInteger(ORDER_MAGIC) == InpMagic)
      {
         if(!trade.OrderDelete(ticket))
            Print(symbol, ": suppression ordre ", ticket, " -> ",
                  trade.ResultRetcodeDescription());
      }
   }
}
//+------------------------------------------------------------------+
