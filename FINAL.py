import math 
import tkinter as tk
from tkinter import filedialog, scrolledtext
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from scipy import stats
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd

VERDE = "#33ff33"
NEGRO = "#0a0a0a"
FUENTE = ("Monospace", 11)

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ARMA-PRONOSTICO v1.0")
        self.configure(bg=NEGRO)
        self.geometry("1100x650")
        self.G = None

        tk.Label(self, text="*** PRONOSTICO ARMA / BOX-COX ***",
                 bg=NEGRO, fg=VERDE, font=("Monospace", 14, "bold")).pack(pady=8)

        marco = tk.Frame(self, bg=NEGRO)
        marco.pack()

        self.p = self._campo(marco, "AR (p):", "1", 0)
        self.q = self._campo(marco, "MA (q):", "1", 1)
        self.h = self._campo(marco, "PASOS (h):", "10", 2)
        self.t = self._campo(marco, "Cantidad sinteticas:", "10",3)

        botones = tk.Frame(self, bg=NEGRO)
        botones.pack(pady=8)
        self._boton(botones, "[ CARGAR DATOS ]", self.cargar)
        self._boton(botones, "[ PRONOSTICAR ]", self.pronosticar)
        self._boton(botones, "[ SINTETICAS ]", self.sinteticas)

        self.fig = Figure(figsize=(7, 3.2), facecolor=NEGRO)
        self.ax = self.fig.add_subplot(211)
        self.ax2=self.fig.add_subplot(212)
        self.fig.subplots_adjust(hspace=0.6, top=0.93, bottom=0.08, left=0.1, right=0.97)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=10)

        self.log = scrolledtext.ScrolledText(self, height=7, bg=NEGRO, fg=VERDE,
                                             insertbackground=VERDE, font=FUENTE)
        self.log.pack(fill="x", padx=10, pady=8)
        self.escribir("> SISTEMA LISTO. CARGUE UN ARCHIVO DE DATOS.")

    def _campo(self, padre, texto, valor, col):
        tk.Label(padre, text=texto, bg=NEGRO, fg=VERDE, font=FUENTE).grid(row=0, column=2*col, padx=4)
        e = tk.Entry(padre, width=5, bg=NEGRO, fg=VERDE, insertbackground=VERDE,
                     font=FUENTE, relief="solid")
        e.insert(0, valor)
        e.grid(row=0, column=2*col+1, padx=(0, 14))
        return e

    def _boton(self, padre, texto, comando):
        tk.Button(padre, text=texto, command=comando, bg=NEGRO, fg=VERDE,
                  activebackground=VERDE, activeforeground=NEGRO,
                  font=FUENTE, relief="solid", bd=1).pack(side="left", padx=6)

    def escribir(self, msg):
        self.log.insert("end", msg + "\n")
        self.log.see("end")

    def cargar(self):
        ruta = filedialog.askopenfilename(filetypes=[("Datos", "*.txt *.csv *.dat")])
        if not ruta:
            return
        if ruta.lower().endswith(".csv"):
            self.G = pd.read_csv(ruta, sep=None, engine="python", decimal=",")
        else:
            self.G = np.loadtxt(ruta, delimiter="," if ruta.endswith(".csv") else None)
        self.escribir(f"> {len(self.G)} DATOS CARGADOS DE {ruta}")

    def pronosticar(self):
        if self.G is None:
            self.escribir("> ERROR: NO HAY DATOS")
            return
        try:
            p, q, h = int(self.p.get()), int(self.q.get()), int(self.h.get())
            pron,corre = pipeline(self.G, p, q, h,1,t)      # <- tu función
        except Exception as ex:
            self.escribir(f"> ERROR: {ex}")
            return
        self.ax.clear()
        n = len(self.G)
        self.ax.set_facecolor(NEGRO)
        self.ax.plot(range(n), self.G, color=VERDE, label="OBSERVADO")
        self.ax.plot(range(n, n + h), pron, color="#ffb000", ls="--", label="PRONOSTICO")
        self.ax.tick_params(colors=VERDE)
        for s in self.ax.spines.values():
            s.set_color(VERDE)
        self.ax.legend(facecolor=NEGRO, labelcolor=VERDE)
        self.ax.grid(color="#115511")
        self.ax2.clear()
        m = corre.shape[1]
        self.ax2.set_facecolor(NEGRO)
        self.ax2.plot(range(m), corre[0], color=VERDE, linewidth=1)
        self.ax2.axhline(0, color=VERDE)
        self.ax2.plot(range(m),corre[1, :], color="#ffb000", ls="--")
        self.ax2.plot(range(m),corre[2, :], color="#ffb000", ls="--")
        self.ax2.set_title("CORRELOGRAMA (ACF)", color=VERDE)
        self.ax2.tick_params(colors=VERDE)
        for s in self.ax2.spines.values():
            s.set_color(VERDE)
        self.canvas.draw()
        self.escribir("> PRONOSTICO: " + " ".join(f"{v:.1f}" for v in pron))
    def sinteticas(self):
        if self.G is None:
            self.escribir("> ERROR: NO HAY DATOS")
            return
        try:
            p, q, h, t = int(self.p.get()), int(self.q.get()), int(self.h.get()), int(self.t.get())
            pipeline(self.G, p, q, h, 2, t)
        except Exception as ex:
            self.escribir(f"> ERROR: {ex}")
            return

def pipeline(G, p, q, h,elec,t):
    def media(C):
        suma=0
        for i in range(len(C)):
            suma=suma+C[i]
        return(suma/len(C))

    def auto_cova(C,k,u):
        suma=0
        for i in range(len(C)-k):
            suma=suma+((C[i]-u)*(C[i+k]-u))
        return(suma/len(C))

    def varianza(C):
        u=media(C)
        suma=0
        for i in range(len(C)):
            suma=suma+((C[i]-u)*(C[i]-u))
        return(suma/len(C))

    def coe_auto_cova(C,k):
        return(auto_cova(C,k)/varianza(C))

    def kurtosis(C):
        u=media(C)
        sigma_2=varianza(C)
        suma=0
        N=len(C)
        for i in range(N):
            suma=suma+((C[i]-u)**4)
        m_4=suma/N
        return(m_4/sigma_2**2)

    def doble_potencia(C,epsilon):
        u=media(C)
        for delta in np.linspace(0,3,120):
            T = np.sign(C-u) * np.abs(C - u)**delta
            if(3-epsilon<kurtosis(T)<3+epsilon):
                return(T,delta)
        else:
            print("Sin solución para delta")
            return None,None
    def MA(E,q,epsilon):
        u_E=media(E)
        varE=varianza(E)
        R=np.zeros(len(E))
        for i in range(0,len(E)):
            R[i]=auto_cova(E,i,u_E)
        if(q==1):
            theta=np.zeros(1)
            for i in range(1000):
                e1=R[0]/(1+(theta[0]**2))
                nuevo=np.zeros(1)
                nuevo[0]=-(R[1]/e1)
                cambio=np.abs(nuevo[0]-theta[0])
                theta=nuevo
                if(cambio<epsilon):
                    break
        if(q==2):
            theta=np.zeros(2)
            for i in range(1000):
                e1=R[0]/(1+theta[0]**2+theta[1]**2)
                nuevo=np.zeros(2)
                nuevo[0]=-(R[1]/e1)+theta[0]*theta[1]
                nuevo[1]=-(R[2]/e1)
                cambio=np.max(np.abs(nuevo-theta))
                theta=nuevo
                if(cambio<epsilon):
                    break
        if(q==3):
            theta=np.zeros(3)
            for i in range(1000):
                e1=R[0]/(1+theta[0]**2+theta[1]**2+theta[2]**2)
                nuevo=np.zeros(3)
                nuevo[0]=-(R[1]/e1)+theta[0]*theta[1]+theta[1]*theta[2]
                nuevo[1]=-(R[2]/e1)+theta[0]*theta[2]
                nuevo[2]=-(R[3]/e1)
                cambio=np.max(np.abs(nuevo-theta))
                theta=nuevo
                if(cambio<epsilon):
                    break
        if(q==0):
           theta=np.zeros(1)
        return theta

    # NORMALIZACION  DE DATOS 

    print("Datos originales:\n")
    print(G)
    C, lam=stats.boxcox(G)
    print("Lambda es: ",lam)
    print("La serie es\n")
    print(C)
    T,delta=doble_potencia(C,0.01)
    print("Delta es: ",delta)
    print("La serie es\n")
    print(T)

    # AUTOCOVARIANZAS



    print("\n\n\n")
    u=media(T)
    var=varianza(T)
    print("LA MEDIA ES: ",u)
    print("LA VARIANZA ES: ",var)
    resultado = np.zeros((len(T),5))
    N=len(T)
    for i in range(0,len(T)):
        a = auto_cova(T,i,u)
        print("C",i," es igual a =",a)
        print("El coeficiente de autocorrelacion ",i," es =",a/var)
        print("\n")
        resultado[i][0]=i## Tipo de Ck 
        resultado[i][1]=a/var## Coeficiente de autocorrelacion
        resultado[i][2]=math.sqrt(N-i-1)
        resultado[i][3]=(-1+(1.96*resultado[i][2]))/(N-i) ##LIMITES DE BUENA AUTOCORRELACION 
        resultado[i][4]=(-1-(1.96*resultado[i][2]))/(N-i)
    corre=np.array([resultado[:,1],resultado[:,3],resultado[:,4]])
    """
    ## PLOTEO DE LOS RESULTADOS (CORRELOGRAMA)
    plt.plot(resultado[:,0], resultado[:,1], marker='o', color='steelblue')
    plt.scatter(resultado[:,0], resultado[:,3], color='red')
    plt.scatter(resultado[:,0], resultado[:,4], color='red')
    plt.plot(resultado[:,0], resultado[:,3], marker='o', color='red')
    plt.plot(resultado[:,0], resultado[:,4], marker='o', color='red')
    plt.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
    plt.xlabel("K")
    plt.ylabel("Coeficiente de autocorrelacion")
    plt.title("Correlograma")
    plt.show()
    """
    # Valor absoluto np.abs() Escoger el tipo de AR(n)
    ## MATRIZ DE PARAMETROS AR(n), en el que se resuelve el sistema de ecuaciones para sacar los phi para la modelacion de la primera serie de tiempo.
    ## Se resuelve por metodo de crammer la matriz con las ecuaciones indexadas, ver la libreta para ver el orden de los valores de autocorrelacion

    if(p==1):
        phis=np.zeros((1))
        phis[0]=resultado[1][1]
        print("Los valores phi's del AR(",p,") son:\n")
        for i in range(0,1):
             print("phi",i+1,"=",phis[i])

    if(p==2):
        phis=np.zeros((2))
        a=resultado[1][1]
        b=resultado[2][1]
        phis[0]=(a-(a*b))/(1-a*a)
        phis[1]=(b-(a*a))/(1-(a*a))
        print("Los valores phi's del AR(",p,") son:\n")
        for i in range(0,2):
             print("phi",i+1,"=",phis[i])
    if(p==3):
        a=resultado[0][1]
        b=resultado[1][1]
        c=resultado[2][1]
        d=resultado[3][1]
        phis=np.zeros((3))
        D=np.linalg.det(np.array([[a,b,c],[b,a,b],[c,b,a]]))
        phis[0]=np.linalg.det(np.array([[b,b,c],[c,a,b],[d,b,a]]))/D
        phis[1]=np.linalg.det(np.array([[a,b,c],[b,c,b],[c,d,a]]))/D
        phis[2]=np.linalg.det(np.array([[a,b,b],[b,a,c],[c,b,d]]))/D
        print("Los valores phi's del AR(",p,") son:\n")
        for i in range(0,3):
            print("phi",i+1,"=",phis[i])

    ## CREACION DE SERIE DE ALEATOREOS
    if(p==1):
        E=np.zeros(len(T))
        E[0]=T[0]
        for i in range(1,len(T)):
            E[i]=T[i]-phis[0]*T[i-1]
    elif(p==2):
        E=np.zeros(len(T))
        E[0]=T[0]
        E[1]=T[1]
        for i in range(2,len(T)):
            E[i]=T[i]-phis[0]*T[i-1]-phis[1]*T[i-2]
    elif(p==3):
        E=np.zeros(len(T))
        E[0]=T[0]
        E[1]=T[1]
        E[2]=T[2]

        for i in range(3,len(T)):
            E[i]=T[i]-phis[0]*T[i-1]-phis[1]*T[i-2]-phis[2]*T[i-3]


    print("SERIE DE ALEATOREOS")
    print(E)
    u_E=media(E)
    var_E=varianza(E)

    print("Media de aleatoreos: ",u_E)
    print("Varianza de aleatoreos: ",var_E)
    s_E=math.sqrt(var_E)
    print("Desviacion estandar de los aleatoreos: ",s_E)


    ## ESTIMACION DE LOS THETA del apartado de MA(q)

    theta=MA(E,q,0.001)
    print("Los valores theta del MA(",q,") son:\n")
    for i in range(len(theta)):
        print("El valor theta",i+1,"es: ",theta[i])

    if(elec==1):
        H=np.zeros(len(T)+h)#Nueva lista para almacenar la serie de preducciones 
        E1=np.zeros(len(E)+h)#Nueva lista para almacenar la serie de errores 
        H[:len(T)]=T
        E1[:len(E)]=T
        rng=np.random.default_rng(42)
        i=len(T)
        print("numero: ",i)
        q1=q
        if (q==0): # Si el modelo MA no existe es entonces ponemos este parche para que funcione todo el programa sin cambiar mucho
            q1=1
        while i<len(T)+h:
            alpha_1=1-rng.random()
            alpha_2=rng.random()
            r=(math.sqrt(-2.0*np.log(alpha_1)))
            w_1=r*np.cos(2*np.pi*alpha_2)#Numero aleatoreo 1 
            w_2=r*np.sin(2*np.pi*alpha_2)#Numero aleatoreo 2 
            H[i]=np.dot(phis,H[i-p:i][::-1])+(s_E*w_1)-np.dot(theta,E1[i-q1:i][::-1])
            E1[i]=(s_E*w_1)
            i+=1
            if(i==len(T)+h):
                break
            H[i]=np.dot(phis,H[i-p:i][::-1])+(s_E*w_2)-np.dot(theta,E1[i-q1:i][::-1])
            i+=1
        # DESNORMALIZACION 
        y=media(C)
        P=(((np.sign(H)*(np.abs(H)**(1/delta)))+y)*lam+1)**(1/lam)
        return P[-h:],corre
    if elec==2:
        series_sinteticas=[]
        rng=np.random.default_rng(42)
        n=len(T)
        for k in range(t):
            S=np.zeros(n)
            E2=np.zeros(n)
            i=0
            while i<n:
                alpha_1=1-rng.random()
                alpha_2=rng.random()
                r=(math.sqrt(-2.0*np.log(alpha_1)))
                w_1=r*np.cos(2*np.pi*alpha_2)#Numero aleatoreo 1 
                w_2=r*np.sin(2*np.pi*alpha_2)#Numero aleatoreo 2 
                E2[i]=s_E*w_1
                i+=1
                if(i>=n):
                    break
                E[i]=s_E*w_2
                i+=1
            for i in range(max(q,p),n):
                S[i]=np.dot(phis,S[i-p:i][::-1])+E2[i]-np.dot(theta,E2[i-q:i][::-1])
            y=media(C)
            P=(((np.sign(S)*(np.abs(S)**(1/delta)))+y)*lam+1)**(1/lam)
            series_sinteticas.append(P.copy())
        series_sinteticas=np.array(series_sinteticas)
        df=pd.DataFrame(series_sinteticas.T)
        df.columns=[f"Serie_{i+1}" for i in range(len(series_sinteticas))]
        df.to_csv("series_sinteticas.csv",index=False)

if __name__ == "__main__":
    App().mainloop()
