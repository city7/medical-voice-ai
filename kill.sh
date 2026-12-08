sudo ss -ltnp 'sport = :10001'
ps -o pid,ppid,stat,args -p 146139
sudo kill -KILL 146139
sudo ss -ltnp 'sport = :10001'