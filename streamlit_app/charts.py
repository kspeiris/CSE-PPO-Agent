import plotly.graph_objects as go
import plotly.express as px
from data_service import FUNDS

PALETTE=['#35DFC0','#77A9FF','#FFCB75','#A993F8','#F0829B','#8EA6BB']
FUND_COLORS=['#5B99FF','#F5C36A','#36CDAA']

def style(fig,height=350,y_title=None):
    fig.update_layout(template='plotly_dark',paper_bgcolor='rgba(0,0,0,0)',plot_bgcolor='rgba(0,0,0,0)',font=dict(family='Arial, sans-serif',size=12,color='#C0CFDF'),colorway=PALETTE,height=height,margin=dict(l=12,r=14,t=15,b=15),legend=dict(orientation='h',y=-0.20,x=0),hoverlabel=dict(bgcolor='#182B40',font_color='#F2F7FC'),hovermode='x unified',yaxis_title=y_title)
    fig.update_xaxes(showgrid=False,zeroline=False)
    fig.update_yaxes(gridcolor='rgba(156,180,200,.12)',zerolinecolor='rgba(156,180,200,.2)')
    return fig

def line(df,columns, height=370,y_title='LKR',names=None):
    fig=go.Figure()
    for i,col in enumerate(columns):
        fig.add_scatter(x=df.Date,y=df[col],name=(names or {}).get(col,col),mode='lines',line=dict(color=PALETTE[i%len(PALETTE)],width=2.6 if i==0 else 1.5))
    return style(fig,height,y_title)

def bars(df,x,y,color=None,barmode='group',height=330):
    fig=px.bar(df,x=x,y=y,color=color,barmode=barmode,color_discrete_sequence=PALETTE)
    return style(fig,height,y).update_layout(hovermode='closest')

def allocation(df):
    fig=go.Figure()
    for i,f in enumerate(FUNDS):
        fig.add_scatter(x=df.Date,y=df[f]*100,name=f,mode='lines',stackgroup='one',line=dict(width=.5,color=FUND_COLORS[i]),hovertemplate='%{y:.2f}%')
    return style(fig,350,'Allocation (%)').update_yaxes(range=[0,100])

def donut(weights):
    fig=go.Figure(go.Pie(labels=FUNDS,values=[weights[f] for f in FUNDS],hole=.72,sort=False,marker=dict(colors=FUND_COLORS,line=dict(color='#101C2B',width=3)),textinfo='percent',hovertemplate='%{label}: %{percent}<extra></extra>'))
    fig.add_annotation(text='100%<br><span style="font-size:12px">allocated</span>',showarrow=False,font=dict(size=21,color='#E7F3FB'))
    return style(fig,270).update_layout(hovermode='closest',showlegend=False)

def allocation_comparison(df):
    """Render the three portfolio states as horizontal stacked allocations."""
    fig=go.Figure()
    for i,fund in enumerate(FUNDS):
        values=df[fund].astype(float)*100
        fig.add_bar(
            name=fund,
            x=values,
            y=df['Portfolio'],
            orientation='h',
            marker_color=FUND_COLORS[i],
            text=values,
            texttemplate='%{text:.1f}%',
            textposition='inside',
            hovertemplate=f'{fund}: %{{x:.2f}}%<extra></extra>',
        )
    return style(fig,320).update_layout(
        barmode='stack',
        xaxis_title='Allocation (%)',
        yaxis_title=None,
        xaxis=dict(range=[0,100],ticksuffix='%'),
        yaxis=dict(categoryorder='array',categoryarray=['Post-shift preview','Target / HOLD reference','Current']),
        hovermode='closest',
        legend=dict(orientation='h',y=-0.24,x=0),
    )

def forecast(df):
    fig=px.line(df,x='step_ahead',y='predicted_simple_return_%',color='fund',markers=True,color_discrete_sequence=FUND_COLORS)
    return style(fig,320,'Simple return (%)').update_layout(xaxis_title='Step ahead',hovermode='x unified')
